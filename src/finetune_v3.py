"""V3-only OOD fine-tuning on pages, independent images, or arithmetic triplets.

Train: OOD pages -> encoder -> optionally EMA-updated VQ + style -> decoder.
Source pages are evaluation-only. Optional frozen codeRecon uses the same triplets.
"""
from __future__ import annotations

import argparse
from copy import deepcopy
import math
from pathlib import Path

import torch

from .adapt import (
    _flatten_content, _max_state_drift, _move_to_cpu, _parameter_snapshot,
    _parameter_drift_stats, _state_snapshot, assignment_agreement,
    collect_page_code_indices, estimate_adaptation_source_mapping,
    evaluate_content_recognition, make_limited_page_loader, mapping_to_int_labels,
    sha256_file, write_adaptation_curves,
)
from .adaptation_visuals import write_adaptation_visual_bundle
from .data import iter_batches_forever, make_v3_page_loader, normalize_content_symbols
from .eval import compare_code_majority_mappings, majority_label_code_consistency_from_mapping
from .finetune_visuals import plot_codebook_drift, plot_finetune_losses, plot_per_style_recognition
from .pipelines.v3_finetuning import (
    configure_finetune_parameters, forward_finetune_page, original_finetune_v3_config,
    iter_finetune_eval_batches, make_random_style_finetune_loader, select_finetune_batch,
)
from .pipelines.catalog import write_pipeline_snapshot
from .pipelines.iid_finetuning import IIDReconstructionLoss, fixed_cell_metrics, make_iid_loader
from .pipelines.frozen_operator import (
    build_finetune_teacher, frozen_operator_loss, evaluate_frozen_operator,
    encoder_gradient_diagnostics,
)
from .train import (
    append_metrics, build_v3_loss, choose_device, evaluate_v3_page_loss,
    flatten_v3_losses, grad_global_norm, resolve_path, setup_seed,
)
from .v3_wrapper import FrozenV3, dump_yaml, load_yaml, save_json


def resolve_finetune_config(config):
    config = dict(config)
    config.setdefault("adaptation_mode", "v3_only_ood")
    if config["adaptation_mode"] not in {"v3_only_ood", "v3_frozen_operator_ood"}:
        raise ValueError("Expected v3_only_ood or v3_frozen_operator_ood")
    with_teacher = config["adaptation_mode"] == "v3_frozen_operator_ood"
    # Fail closed instead of silently ignoring an inherited arithmetic/replay setting.
    if config.get("source_replay_enabled") or (config.get("source_plus_checkpoint") and not with_teacher):
        raise ValueError("Replay is disabled; a teacher requires v3_frozen_operator_ood")
    if config.get("train_plus_during_adaptation", False):
        raise ValueError("Fine-tuning cannot update the teacher")
    if with_teacher:
        if not config.get("source_plus_checkpoint") or config.get("finetune_input_mode") not in {
            "same_style_triplet", "random_style_triplet"
        }:
            raise ValueError("Frozen-operator mode requires a teacher and image-triplet input")
        if config.get("target_grad_start_step", 0) or config.get("target_grad_warmup_steps", 0):
            raise ValueError("Frozen-operator fine-tuning uses a constant target weight, not a schedule")
        if config.get("pred_freeze_codebook", True) is not True:
            raise ValueError("Prediction codebook must remain frozen")
        for key, default in (("plus_loss_weight", 0.0), ("target_grad_weight", 1.0)):
            config.setdefault(key, default)
            if not math.isfinite(float(config[key])) or float(config[key]) < 0:
                raise ValueError(f"{key} must be finite and nonnegative")
    config.setdefault("ood_update_codebook", False)
    if not isinstance(config["ood_update_codebook"], bool):
        raise ValueError("ood_update_codebook must be a boolean")
    if config.get("source_update_codebook"):
        raise ValueError("Source pages are evaluation-only; source_update_codebook must be false")
    for name in ("plus_loss_weight", "plus_l1_loss_weight", "target_grad_weight",
                 "pred_commit_loss_weight", "target_vq_ce_loss_weight",
                 "triplet_self_recon_loss_weight", "triplet_v3_structure_loss_weight",
                 "ood_self_recon_loss_weight", "predicted_image_recon_loss_weight"):
        if with_teacher and name in {"plus_loss_weight", "target_grad_weight"}:
            continue
        if float(config.get(name, 0)) != 0:
            raise ValueError(f"{name} is not part of the V3-only objective.")
    if config.get("resume_checkpoint"):
        raise ValueError("This entry point starts fresh; resume is not implemented.")
    symbols = normalize_content_symbols(config["content_symbols"])
    config["content_symbols"] = symbols
    config["v3_n_fragments"] = len(symbols)
    config.setdefault("seed", 0)
    config.setdefault("finetune_input_mode", "page")
    config.setdefault("finetune_structure_loss_weight", 1.0)
    config.setdefault("finetune_recon_loss_weight", 1.0)
    config.setdefault("finetune_update_bn_stats", True)
    if not isinstance(config["finetune_update_bn_stats"], bool):
        raise ValueError("finetune_update_bn_stats must be a boolean")
    recon_weight = float(config["finetune_recon_loss_weight"])
    if not math.isfinite(recon_weight) or recon_weight < 0:
        raise ValueError("finetune_recon_loss_weight must be finite and nonnegative")
    config.setdefault("finetune_triplet_eval_seed", 7701)
    config.setdefault("finetune_drop_last", False)
    config.setdefault("finetune_train_pages_per_style", 0)
    config.setdefault("finetune_train_images_per_cell", 0)
    config.setdefault("finetune_subset_seed", 0)
    for key in ("finetune_train_pages_per_style", "finetune_train_images_per_cell", "finetune_subset_seed"):
        value = config[key]
        if not isinstance(value, int) or isinstance(value, bool) or value < 0:
            raise ValueError(f"{key} must be a nonnegative integer")
    if config["finetune_train_pages_per_style"] and config["finetune_input_mode"] != "random_style_triplet":
        raise ValueError("Training page subsets currently require random_style_triplet")
    if config["finetune_train_images_per_cell"] and (
        config["finetune_input_mode"] != "iid_image" or config.get("finetune_cell_split") != "full"
    ):
        raise ValueError("finetune_train_images_per_cell requires iid_image with full cell coverage")
    if config["finetune_input_mode"] not in {"page", "same_style_triplet", "random_style_triplet", "iid_image"}:
        raise ValueError("Unknown finetune_input_mode")
    structure_weight = float(config["finetune_structure_loss_weight"])
    if not math.isfinite(structure_weight) or structure_weight < 0:
        raise ValueError("finetune_structure_loss_weight must be finite and nonnegative")
    if config["finetune_input_mode"] == "random_style_triplet":
        if structure_weight != 0 or config["decoder_style_mode"] != "fragment":
            raise ValueError("Random-style triplets require structure weight 0 and fragment decoder style")
    if config["finetune_input_mode"] == "iid_image":
        if config.get("finetune_cell_split") not in {"full", "checkerboard", "complement"}:
            raise ValueError("iid_image requires finetune_cell_split: full, checkerboard or complement")
        if (structure_weight != 0 or recon_weight != 1 or config["decoder_style_mode"] != "fragment"
                or config["ood_update_codebook"]):
            raise ValueError("iid_image requires reconstruction weight 1, structure 0, fragment style and frozen VQ")
    elif "finetune_cell_split" in config:
        raise ValueError("finetune_cell_split requires iid_image")
    if int(config["finetune_triplet_eval_seed"]) < 0:
        raise ValueError("finetune_triplet_eval_seed must be nonnegative")
    config.setdefault("device", "cuda")
    config.setdefault("output_root", "runs")
    config.setdefault("max_steps", 10000)
    config.setdefault("eval_interval", 250)
    config.setdefault("adaptation_visual_interval", 1000)
    config.setdefault("v3_adaptation_learning_rate", 1e-4)
    config.setdefault("v3_adaptation_weight_decay", 0.01)
    config.setdefault("num_workers", 4)
    config.setdefault("pin_memory", True)
    config.setdefault("dataloader_prefetch_factor", 2)
    config.setdefault("fragment_len", 32)
    config.setdefault("eval_page_batch_size", 8)
    config.setdefault("mapping_batch_size", 128)
    config.setdefault("mapping_max_pages", 512)
    config.setdefault("val_max_pages", 128)
    config.setdefault("source_replay_val_max_pages", 128)
    config.setdefault("ood_test_max_pages", 0)
    config.setdefault("seen_test_max_pages", 0)
    for key in ("max_steps", "eval_interval", "adaptation_visual_interval", "batch_size"):
        if int(config[key]) <= 0:
            raise ValueError(f"{key} must be positive.")
    lr = float(config["v3_adaptation_learning_rate"])
    wd = float(config["v3_adaptation_weight_decay"])
    if not math.isfinite(lr) or lr <= 0 or not math.isfinite(wd) or wd < 0:
        raise ValueError("Invalid fine-tuning LR/weight decay.")
    config.update(source_replay_enabled=False, source_update_codebook=False,
                  train_plus_during_adaptation=False,
                  v3_adaptation_scope="full_v3")
    return config


def build_finetune_model(config, run_dir, device):
    source_config = resolve_path(config["v3_config"])
    effective = original_finetune_v3_config(
        load_yaml(source_config), config["decoder_style_mode"],
        config["finetune_structure_loss_weight"],
        recon_weight=config.get("finetune_recon_loss_weight", 1.0),
    )
    if int(effective["model_config"]["n_fragments"]) != config["v3_n_fragments"]:
        raise ValueError("Checkpoint architecture and dataset fragment counts differ.")
    if config["ood_update_codebook"] and effective["model_config"].get("quantizer", "ema") != "ema":
        raise ValueError("Fine-tuning codebook updates currently support only native EMA VQ")
    effective_path = run_dir / "v3_effective_config.yaml"
    dump_yaml(effective, effective_path)
    checkpoint = resolve_path(config["v3_checkpoint"])
    # Default wrapper calls (mapping/visualization) stay read-only. Only the
    # explicitly configured image-training forward may update EMA atoms.
    v3 = FrozenV3(resolve_path(config["v3_root"]), effective_path, checkpoint,
                  device=device, trainable=True, freeze_codebook=True)
    # Loading this substrate must be exact; no silently initialized model weights.
    state = torch.load(checkpoint, map_location="cpu")
    v3.model.load_state_dict(state["model"], strict=True)
    params = configure_finetune_parameters(v3)
    config.update(
        resolved_v3_config=str(effective_path), resolved_v3_source_config=str(source_config),
        resolved_v3_checkpoint=str(checkpoint), resolved_v3_checkpoint_sha256=sha256_file(checkpoint),
        resolved_run_dir=str(run_dir), resolved_loss_config=effective["loss_config"],
    )
    return v3, params


def finetune(config):
    config = resolve_finetune_config(config)
    setup_seed(int(config["seed"]))
    device = choose_device(config["device"])
    run_dir = resolve_path(config["output_root"]) / config["run_name"]
    if (run_dir / "metrics.csv").exists():
        raise FileExistsError(f"Refusing to overwrite existing metrics: {run_dir}")
    (run_dir / "vis").mkdir(parents=True, exist_ok=True)
    (run_dir / "diagnostics").mkdir(exist_ok=True)
    v3, parameters = build_finetune_model(config, run_dir, device)
    teacher = (build_finetune_teacher(v3, config)
               if config["adaptation_mode"] == "v3_frozen_operator_ood" else None)
    initial_teacher = None if teacher is None else _state_snapshot(teacher)
    dump_yaml(config, run_dir / "config.yaml")
    write_pipeline_snapshot(config, run_dir, "finetune_v3")
    loss_fn = build_v3_loss(v3, include_rank=False)
    # Health on complete pages always uses the original objective, even when
    # the training arm disables structure. It never selects the checkpoint.
    health_loss_fn = deepcopy(loss_fn)
    health_loss_fn.config["weights"]["recon_loss"] = 1.0
    for name in ("content_loss", "style_loss", "sample_loss", "fragment_loss"):
        health_loss_fn.config["weights"][name] = 1.0
    optimizer = torch.optim.AdamW(
        parameters, lr=float(config["v3_adaptation_learning_rate"]),
        weight_decay=float(config["v3_adaptation_weight_decay"]),
    )
    initial_vq = _state_snapshot(v3.model.vq)
    initial_codebook = v3.model.vq.codebook.detach().cpu().clone()
    initial_encoder = _parameter_snapshot(v3.model.encoder)
    initial_decoder = _parameter_snapshot(v3.model.decoder)
    initial_bn = {name: value.detach().cpu().clone()
                  for name, value in v3.model.named_buffers()
                  if name.endswith(("running_mean", "running_var", "num_batches_tracked"))}
    label_count = len(config["content_symbols"])
    page_kwargs = dict(batch_size=int(config["eval_page_batch_size"]),
                       fragment_len=int(config["fragment_len"]),
                       n_fragments=label_count, content_symbols=config["content_symbols"])
    mode = config["finetune_input_mode"]
    triplet_mode = mode in {"same_style_triplet", "random_style_triplet"}
    iid = mode == "iid_image"
    input_fragments = 1 if iid else 3 if triplet_mode else label_count
    if iid:
        loss_fn = IIDReconstructionLoss()
        train_loader = make_iid_loader(config, resolve_path(config["ood_adapt_dir"]), training=True)
        val_loader = make_iid_loader(config, resolve_path(config["ood_val_dir"]))
        test_loader = make_iid_loader(config, resolve_path(config["ood_test_dir"]), test=True)
        if not train_loader.dataset.styles == val_loader.dataset.styles == test_loader.dataset.styles:
            raise ValueError("OOD train, val and test styles must agree for cell splits")
        save_json(val_loader.dataset.sampling_manifest(), run_dir / "validation_data_manifest.json")
    else:
        val_loader = make_limited_page_loader(
            config["ood_val_dir"], max_pages=int(config["val_max_pages"]), **page_kwargs)
    source_loader = make_limited_page_loader(
        config["source_replay_val_dir"],
        max_pages=int(config["source_replay_val_max_pages"]), **page_kwargs)
    objective_val_loader = (
        make_random_style_finetune_loader(config, resolve_path(config["ood_val_dir"]), training=False)
        if config["finetune_input_mode"] == "random_style_triplet" else val_loader)
    if triplet_mode:
        manifest = []
        for batch in iter_finetune_eval_batches(objective_val_loader, config):
            if "page_paths" in batch:
                manifest.extend({"page_paths": list(paths), "numbers": numbers,
                                 "positions": positions, "style_labels": styles}
                                for paths, numbers, positions, styles in zip(
                                    zip(*batch["page_paths"]), batch["sampled_numbers"].tolist(),
                                    batch["fragment_positions"].tolist(), batch["style_labels"].tolist()))
            else:
                manifest.extend({"page_path": path, "numbers": numbers, "positions": positions}
                                for path, numbers, positions in zip(
                                    batch["page_path"], batch["sampled_numbers"].tolist(),
                                    batch["fragment_positions"].tolist()))
        save_json({"seed": config["finetune_triplet_eval_seed"], "samples": manifest},
                  run_dir / "validation_triplets.json")
    v3.eval()
    initial_mapping = estimate_adaptation_source_mapping(v3, config)
    fixed_mapping = mapping_to_int_labels(initial_mapping)
    source_reference = collect_page_code_indices(v3, source_loader)
    save_json(initial_mapping, run_dir / "source_code_to_letter_mapping_initial.json")

    def recognize(path, current, max_pages, *, loader=None):
        result = evaluate_content_recognition(
            v3, path, current_code_to_label=current, fixed_code_to_label=fixed_mapping,
            batch_size=int(config["eval_page_batch_size"]),
            fragment_len=int(config["fragment_len"]), content_symbols=config["content_symbols"],
            operation_label_count=label_count, max_pages=int(max_pages),
            page_loader=loader, report_fixed_cells=loader is not None,
        )
        if loader is not None:
            result.update(fixed_cell_metrics(result["fixed_by_cell"], loader.dataset.styles,
                                             config["finetune_cell_split"]))
        return result

    def evaluate(step, *, test=False):
        v3.eval()
        mapping = estimate_adaptation_source_mapping(v3, config)
        current = mapping_to_int_labels(mapping)
        payload = {
            "step": step,
            "ood_val": recognize(config["ood_val_dir"], current, config["val_max_pages"],
                                 loader=val_loader if iid else None),
            "source_val": recognize(config["source_replay_val_dir"], current,
                                    config["source_replay_val_max_pages"]),
            "ood_val_v3_loss": evaluate_v3_page_loss(
                v3, loss_fn, iter_finetune_eval_batches(objective_val_loader, config)),
            "source_val_v3_loss": evaluate_v3_page_loss(v3, health_loss_fn, source_loader),
            "source_assignment_agreement": assignment_agreement(
                source_reference, collect_page_code_indices(v3, source_loader)),
            "source_mapping_majority_agreement": compare_code_majority_mappings(fixed_mapping, current),
        }
        if triplet_mode:
            payload["ood_full_page_v3_loss"] = evaluate_v3_page_loss(v3, health_loss_fn, val_loader)
        if teacher is not None:
            payload["ood_addition"] = evaluate_frozen_operator(
                v3, teacher, objective_val_loader, config, mapping, fixed_mapping)
            payload["combined_val_objective"] = (
                payload["ood_val_v3_loss"]["v3_total_loss"]
                + payload["ood_addition"]["weighted_arithmetic_loss"])
        if test:
            payload["ood_test"] = recognize(config["ood_test_dir"], current, config["ood_test_max_pages"],
                                            loader=test_loader if iid else None)
            payload["seen_test"] = recognize(config["seen_test_dir"], current, config["seen_test_max_pages"])
        return payload, mapping

    def visuals(payload, mapping, tag):
        for domain, recognition, data_dir in (
            ("ood", payload["ood_val"], config["ood_val_dir"]),
            ("source", payload["source_val"], config["source_replay_val_dir"]),
        ):
            if domain == "ood" and iid and config["finetune_cell_split"] != "full":
                # The legacy image bundle reloads complete pages from disk, including held-out cells.
                continue
            write_adaptation_visual_bundle(
                v3=v3, addition_model=teacher, config={**config, "adaptation_visual_data_dir": data_dir},
                run_dir=run_dir, tag=tag, state_label=(
                    f"{'V3 + frozen codeRecon' if teacher is not None else 'V3-only'} "
                    f"{config['decoder_style_mode']}: {tag}"),
                current_source_mapping=mapping, recognition=recognition, domain=domain,
            )

    def metrics(payload, mapping, losses=None, batch_samples=None, arithmetic=None, gradient_stats=None):
        drift = _max_state_drift(v3.model.vq, initial_vq)
        if not config["ood_update_codebook"] and drift != 0:
            raise RuntimeError(f"Frozen VQ state drifted: {drift}")
        atom_delta = v3.model.vq.codebook.detach().cpu().double() - initial_codebook.double()
        atom_l2 = atom_delta.norm(dim=-1)
        if not torch.isfinite(atom_l2).all():
            raise RuntimeError("Nonfinite codebook atoms")
        consistency = majority_label_code_consistency_from_mapping(mapping, label_counts=(label_count,))
        row = {
            "step": payload["step"], "val_objective": payload["ood_val_v3_loss"]["v3_total_loss"],
            "optim_loss": None if losses is None else float(losses["total_loss"].detach()),
            **flatten_v3_losses("optim_ood", losses),
            **{f"val_{k}": value for k, value in payload["ood_val_v3_loss"].items()},
            **{f"source_val_{k}": value for k, value in payload["source_val_v3_loss"].items()},
            **{f"ood_full_page_{k}": value for k, value in payload.get("ood_full_page_v3_loss", {}).items()},
            **_flatten_content("val", payload["ood_val"]),
            **_flatten_content("source_val", payload["source_val"]),
            **consistency, "mlccr_operation": consistency[f"mlccr_{label_count}"],
            "mlccr_all": consistency[f"mlccr_{label_count}"],
            "source_assignment_agreement": payload["source_assignment_agreement"],
            "source_mapping_majority_agreement": payload["source_mapping_majority_agreement"]["agreement"],
            "encoder_grad_norm": grad_global_norm(v3.model.encoder.parameters()),
            "decoder_grad_norm": grad_global_norm(v3.model.decoder.parameters()),
            "codebook_max_abs_drift": drift,
            "codebook_atom_mean_l2_drift": float(atom_l2.mean()),
            "codebook_atom_max_l2_drift": float(atom_l2.max()),
            "optim_ood_update_codebook": config["ood_update_codebook"],
            "vq_grad_norm": grad_global_norm(v3.model.vq.parameters()),
            "optim_encoder_lr": optimizer.param_groups[0]["lr"],
            "optim_decoder_lr": optimizer.param_groups[0]["lr"],
            "optim_structure_weight": float(config["finetune_structure_loss_weight"]),
            "optim_recon_weight": float(config["finetune_recon_loss_weight"]),
            "optim_bn_update_stats": config["finetune_update_bn_stats"],
            "optim_input_fragments": input_fragments,
            "optim_batch_samples": batch_samples,
            "optim_image_count": None if batch_samples is None else batch_samples * input_fragments,
            "bn_max_abs_drift": max(
                (float((value.detach().cpu().double() - initial_bn[name].double()).abs().max())
                 for name, value in v3.model.named_buffers() if name in initial_bn), default=0.0),
        }
        if not config["finetune_update_bn_stats"] and row["bn_max_abs_drift"] != 0:
            raise RuntimeError("Frozen BatchNorm running statistics changed")
        for name, weight in config["resolved_loss_config"]["weights"].items():
            row[f"optim_weighted_{name}"] = (
                None if losses is None else 0.0 if weight == 0 else weight * float(losses[name].detach()))
        if teacher is not None:
            teacher_drift = _max_state_drift(teacher, initial_teacher)
            teacher_grad = grad_global_norm(teacher.parameters())
            if teacher_drift != 0 or teacher_grad != 0:
                raise RuntimeError("Frozen teacher changed or acquired parameter gradients")
            row.update(plus_max_abs_drift=teacher_drift, plus_grad_norm=teacher_grad,
                       optim_arithmetic_weight=float(config["plus_loss_weight"]),
                       effective_target_grad_weight=float(config["target_grad_weight"]),
                       val_combined_objective=payload["combined_val_objective"],
                       **{f"val_{k}": value for k, value in payload["ood_addition"].items()})
            for key in ("pred_mse_loss", "target_mse_loss", "pred_direction_loss", "target_direction_loss",
                        "raw_arithmetic_loss", "weighted_arithmetic_loss", "pred_commit_loss"):
                row[f"optim_{key}"] = None if arithmetic is None else float(arithmetic[key].detach())
            for key in ("optim_v3_encoder_grad_norm", "optim_arithmetic_encoder_grad_norm",
                        "optim_arithmetic_to_v3_grad_ratio"):
                row[key] = None if gradient_stats is None else gradient_stats[key]
            if arithmetic is not None:
                row["optim_loss"] += float(arithmetic["weighted_arithmetic_loss"].detach())
        for name, module, initial in (("encoder", v3.model.encoder, initial_encoder),
                                      ("decoder", v3.model.decoder, initial_decoder)):
            row.update({f"{name}_{key}": value for key, value in _parameter_drift_stats(module, initial).items()})
        if not math.isfinite(row["val_objective"]):
            raise RuntimeError("Nonfinite validation objective.")
        append_metrics(run_dir / "metrics.csv", run_dir / "metrics.jsonl", row)
        return row

    def plots():
        write_adaptation_curves(run_dir / "metrics.csv", run_dir / "vis/adaptation_curves.png")
        plot_finetune_losses(run_dir / "metrics.csv", run_dir / "vis/loss_curves.png")
        plot_per_style_recognition(run_dir)
        plot_codebook_drift(run_dir / "metrics.csv", run_dir / "vis/codebook_drift.png")

    baseline, mapping = evaluate(0, test=True)
    save_json(baseline, run_dir / "baseline.json")
    save_json(baseline, run_dir / "diagnostics/step_00000000.json")
    metrics(baseline, mapping)
    visuals(baseline, mapping, "baseline")
    plots()
    if mode == "random_style_triplet":
        train_loader = make_random_style_finetune_loader(config, resolve_path(config["ood_adapt_dir"]), training=True)
    elif not iid:
        train_loader = make_v3_page_loader(
            resolve_path(config["ood_adapt_dir"]), batch_size=int(config["batch_size"]),
            fragment_len=int(config["fragment_len"]), n_fragments=label_count,
            content_symbols=config["content_symbols"], shuffle=True, deterministic=False,
            sample_seed=int(config["seed"]), num_workers=int(config["num_workers"]),
            pin_memory=bool(config["pin_memory"]), prefetch_factor=config["dataloader_prefetch_factor"],
            generator=torch.Generator().manual_seed(int(config["seed"])),
            drop_last=bool(config["finetune_drop_last"]),
        )
    if len(train_loader) == 0:
        raise ValueError("Empty OOD fine-tuning dataset.")
    if iid or mode == "random_style_triplet":
        manifest = train_loader.dataset.sampling_manifest()
        manifest["full_batches_per_traversal"] = len(train_loader)
        source_manifest = resolve_path(config["ood_adapt_dir"]).parent / "manifest.json"
        if source_manifest.exists():
            manifest["source_manifest_sha256"] = sha256_file(source_manifest)
        save_json(manifest, run_dir / "training_data_manifest.json")
        print(f"OOD training pool: {manifest['selected_page_count']} pages, "
              f"{manifest['selected_fragment_count']} fragments, "
              f"{manifest['style_page_counts']}; {len(train_loader)} batches/traversal", flush=True)
    batches = iter_batches_forever(train_loader)
    triplet_generator = torch.Generator().manual_seed(int(config["seed"]))
    best_value = float("inf")
    max_steps = int(config["max_steps"])
    for step in range(1, max_steps + 1):
        optimizer.zero_grad(set_to_none=True)
        batch = select_finetune_batch(next(batches), config, triplet_generator)
        output = forward_finetune_page(
            v3, loss_fn, batch, update_bn_stats=config["finetune_update_bn_stats"],
            update_codebook=config["ood_update_codebook"])
        do_eval = (step == 1 or step == max_steps or step % int(config["eval_interval"]) == 0
                   or step % int(config["adaptation_visual_interval"]) == 0)
        arithmetic = gradient_stats = None
        total_loss = output.losses["total_loss"]
        if teacher is not None:
            arithmetic, _ = frozen_operator_loss(v3, teacher, output.content_vq, config)
            if do_eval:
                gradient_stats = encoder_gradient_diagnostics(
                    v3, total_loss, arithmetic["weighted_arithmetic_loss"])
            total_loss = total_loss + arithmetic["weighted_arithmetic_loss"]
        if not torch.isfinite(total_loss):
            raise RuntimeError(f"Nonfinite training loss at step {step}.")
        total_loss.backward()
        optimizer.step()
        if not do_eval:
            continue
        payload, mapping = evaluate(step)
        save_json(payload, run_dir / f"diagnostics/step_{step:08d}.json")
        save_json(mapping, run_dir / f"source_code_to_letter_mapping_step_{step}.json")
        save_json(mapping, run_dir / "source_code_to_letter_mapping_latest.json")
        row = metrics(payload, mapping, output.losses, batch_samples=len(batch["images"]),
                      arithmetic=arithmetic, gradient_stats=gradient_stats)
        state = _move_to_cpu({
            "step": step, "v3_model": v3.model.state_dict(), "optimizer": optimizer.state_dict(),
            "config": config, "val_objective": row["val_objective"],
        })
        if teacher is not None:
            state["addition_model"] = _move_to_cpu(teacher.state_dict())
        torch.save(state, run_dir / "latest.pt")
        if row["val_objective"] < best_value:
            best_value = row["val_objective"]
            torch.save(state, run_dir / "best_1.pt")
        if step % int(config["adaptation_visual_interval"]) == 0 or step == max_steps:
            visuals(payload, mapping, f"step_{step:08d}")
        plots()
        print(f"step={step} loss={row['optim_loss']:.6f} val_loss={row['val_objective']:.6f} "
              f"ood_recognition={row['val_all_accuracy']:.4f} "
              f"source_recognition={row['source_val_all_accuracy']:.4f} "
              f"source_purity={row['source_val_code_purity']:.4f} "
              f"vq_state_drift={row['codebook_max_abs_drift']:.6g} "
              f"atom_l2={row['codebook_atom_mean_l2_drift']:.6g}", flush=True)

    final, mapping = evaluate(max_steps, test=True)
    save_json(final, run_dir / "final_evaluation.json")
    visuals(final, mapping, f"final_step_{max_steps:08d}")
    summary = {
        "run_name": config["run_name"], "adaptation_mode": config["adaptation_mode"],
        "baseline": baseline, "final": final, "best_label_free_val_objective": best_value,
        "delta_ood_test_au": final["ood_test"]["au_accuracy"] - baseline["ood_test"]["au_accuracy"],
        "seen_retention_delta_au": final["seen_test"]["au_accuracy"] - baseline["seen_test"]["au_accuracy"],
        "codebook_max_abs_drift": _max_state_drift(v3.model.vq, initial_vq),
    }
    best = torch.load(run_dir / "best_1.pt", map_location=device)
    v3.model.load_state_dict(best["v3_model"], strict=True)
    best_payload, mapping = evaluate(int(best["step"]), test=True)
    best_payload["val_objective"] = best["val_objective"]
    save_json(best_payload, run_dir / "best_1_evaluation.json")
    visuals(best_payload, mapping, f"best_step_{best['step']:08d}")
    summary["best_step"] = best["step"]
    summary["best"] = best_payload
    if teacher is not None:
        summary["plus_max_abs_drift"] = _max_state_drift(teacher, initial_teacher)
        summary["checkpoint_selection"] = "unchanged V3 validation objective; addition is diagnostic"
    save_json(summary, run_dir / "adaptation_summary.json")
    print(f"Completed {max_steps} steps; best step={best['step']}; run={run_dir}", flush=True)
    return run_dir


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--config", required=True)
    parser.add_argument("--run_name")
    parser.add_argument("--max_steps", type=int)
    args = parser.parse_args()
    config = load_yaml(args.config)
    for key in ("run_name", "max_steps"):
        if getattr(args, key) is not None:
            config[key] = getattr(args, key)
    finetune(config)


if __name__ == "__main__":
    main()
