"""V3 new-content fine-tuning, with independent replay and V3-loss switches."""
import argparse
import json
from copy import deepcopy
import math
import os
from pathlib import Path
import shutil

import numpy as np
import torch

from .adapt import _move_to_cpu, _state_snapshot, _max_state_drift, sha256_file
from .content_expansion_eval import collect, maps_from_counts, score, joint_health, visuals, plot_curves
from .data import iter_batches_forever
from .pipelines.content_expansion import (
    SYMBOLS, LOSS_KEYS, page_loader, expanded_state, build_model,
    effective_config, forward_domains, update_image_ema,
)
from .pipelines.catalog import write_pipeline_snapshot
from .train import setup_seed, choose_device, build_v3_loss, append_metrics, grad_global_norm, resolve_path
from .v3_wrapper import FrozenV3, load_yaml, dump_yaml, save_json


def resolve_config(config):
    config = dict(config)
    if config["adaptation_mode"] != "v3_new_content":
        raise ValueError("Use adaptation_mode: v3_new_content")
    if not isinstance(config["source_replay_enabled"], bool):
        raise ValueError("source_replay_enabled must be boolean")
    if config["finetune_structure_loss_weight"] not in (0, 1):
        raise ValueError("The registered factorial uses V3 loss weight 0 or 1")
    if config.get("source_plus_checkpoint"):
        raise ValueError("No arithmetic in this new-content experiment")
    config.setdefault("content_forward_mode", "separate")
    config.setdefault("content_codebook_size", 22)
    if type(config["content_codebook_size"]) is not int or config["content_codebook_size"] <= 16:
        raise ValueError("content_codebook_size must be an integer greater than source K16")
    if config["content_forward_mode"] not in {"separate", "mixed"}:
        raise ValueError("content_forward_mode must be separate or mixed")
    for key in ("seed", "max_steps", "eval_interval", "visual_interval", "new_batch_size",
                "old_batch_size", "eval_batch_size", "mapping_pages_per_style",
                "val_pages_per_style", "test_pages_per_style", "num_workers"):
        if not isinstance(config[key], int) or config[key] < (0 if key in {"seed", "num_workers"} else 1):
            raise ValueError(f"Invalid {key}")
    if config["new_batch_size"] * 6 != config["old_batch_size"] * 16:
        raise ValueError("Replay must add the same number of old images as new images")
    for key in ("learning_rate", "weight_decay", "replay_loss_weight"):
        if not math.isfinite(config[key]) or config[key] < 0:
            raise ValueError(f"Invalid {key}")
    if config["learning_rate"] <= 0:
        raise ValueError("Learning rate must be positive")
    return config


def validate_resume(config, checkpoint):
    """Continue optimization, permitting only an explicit forward-mode intervention."""
    previous = checkpoint["config"]
    if config.get("content_codebook_size", 22) != previous.get("content_codebook_size", 22):
        raise ValueError("Resume changes content_codebook_size; initialize a fresh expansion")
    keys = ("adaptation_mode", "seed", "source_replay_enabled", "replay_loss_weight",
            "finetune_structure_loss_weight", "new_batch_size", "old_batch_size",
            "eval_batch_size", "mapping_pages_per_style", "val_pages_per_style",
            "test_pages_per_style", "learning_rate", "weight_decay")
    for key in keys:
        if config[key] != previous[key]:
            raise ValueError(f"Resume changes registered setting: {key}")
    for key in ("v3_root", "v3_config", "v3_checkpoint", "expanded_checkpoint",
                "new_data_root", "old_data_root"):
        if resolve_path(config[key]) != resolve_path(previous[key]):
            raise ValueError(f"Resume changes provenance: {key}")
    for key in ("resolved_loss_config", "expanded_checkpoint_sha256"):
        if key in config and key in previous and config[key] != previous[key]:
            raise ValueError(f"Resume changed resolved state: {key}")
    if not 0 < checkpoint["step"] < config["max_steps"]:
        raise ValueError("max_steps must exceed the resumed checkpoint step")
    if "optimizer" not in checkpoint or "v3_model" not in checkpoint:
        raise ValueError("Resume requires both model and optimizer state")


def restore_continuation(config, v3, optimizer, run_dir):
    path = resolve_path(config["resume_checkpoint"])
    checkpoint = torch.load(path, map_location="cpu", weights_only=False)
    validate_resume(config, checkpoint)
    best_path = path.parent / "best_1.pt"
    best = torch.load(best_path, map_location="cpu", weights_only=False)
    validate_resume(config, best)
    if best["step"] > checkpoint["step"]:
        raise ValueError("Parent best checkpoint is newer than resume checkpoint")
    best_value = float(best["val_objective"])
    if not math.isfinite(best_value):
        raise ValueError("Nonfinite inherited selection objective")
    v3.model.load_state_dict(checkpoint["v3_model"], strict=True)
    optimizer.load_state_dict(checkpoint["optimizer"])
    shutil.copy2(best_path, run_dir / "best_1.pt")
    info = dict(parent_run=str(path.parent), checkpoint=str(path),
                checkpoint_sha256=sha256_file(path), start_step=int(checkpoint["step"]),
                target_step=config["max_steps"], additional_steps=config["max_steps"] - checkpoint["step"],
                parent_best_step=int(best["step"]), parent_best_objective=best_value,
                parent_best_sha256=sha256_file(best_path),
                previous_forward_mode=checkpoint["config"].get("content_forward_mode", "separate"),
                content_forward_mode=config["content_forward_mode"],
                rng_policy="Model/optimizer/EMA/BN restored; RNG and shuffled data streams restart at configured seed; not bitwise uninterrupted training")
    save_json(info, run_dir / "continuation.json")
    print("RESUME", info, flush=True)
    return int(checkpoint["step"]), best_value


@torch.no_grad()
def prepare(config):
    """One shared, label-free expansion for all arms at this codebook size."""
    from sklearn.cluster import KMeans
    if config.get("resume_checkpoint"):
        raise ValueError("--prepare cannot resume optimization")
    target = resolve_path(config["expanded_checkpoint"])
    if target.exists():
        raise FileExistsError(target)
    target.parent.mkdir(parents=True, exist_ok=True)
    setup_seed(config["seed"])
    device = choose_device(config["device"])
    source_path = resolve_path(config["v3_checkpoint"])
    v3 = FrozenV3(resolve_path(config["v3_root"]), resolve_path(config["v3_config"]),
                  source_path, device, trainable=False, freeze_codebook=True)
    source = torch.load(source_path, map_location="cpu", weights_only=False)["model"]
    v3.model.load_state_dict(source, strict=True)
    if len(v3.model.vq.codebook) != 16 or v3.native_vq_dim != v3.content_dim:
        raise ValueError("Expansion currently supports the native C512/K16 HEX substrate")
    v3.eval()
    features, paths = [], []
    for batch in page_loader(config, "new", "train", pages_per_style=config["mapping_pages_per_style"]):
        content, _ = v3.encode_triplet(batch["images"])
        features.append(content.reshape(-1, v3.content_dim).cpu())
        paths.extend(batch["page_path"])
    # No content/style labels are passed to clustering or to the expanded model.
    features = torch.cat(features).numpy()
    added_codes = config["content_codebook_size"] - 16
    estimator = KMeans(n_clusters=added_codes, n_init=10, random_state=config["seed"])
    centers = torch.tensor(estimator.fit(features).cluster_centers_)
    path = target.parent / "expanded_v3_config.yaml"
    dump_yaml(effective_config(config), path)
    expanded = FrozenV3(resolve_path(config["v3_root"]), path, None, device,
                        trainable=False, freeze_codebook=True)
    template = {k: v.cpu() for k, v in expanded.model.state_dict().items()}
    state = expanded_state(source, template, centers)
    expanded.model.load_state_dict(state, strict=True)
    metadata = dict(symbols=SYMBOLS, source_checkpoint=str(source_path),
                    source_sha256=sha256_file(source_path), initialization=f"unlabeled new-train KMeans, {added_codes} centroids",
                    content_codebook_size=config["content_codebook_size"], added_codes=added_codes,
                    seed=config["seed"], initialization_page_paths=paths,
                    new_dataset_manifest_sha256=sha256_file(resolve_path(config["new_data_root"]) / "manifest.json"))
    torch.save({"model": state, **metadata}, target)
    save_json({**metadata, "expanded_sha256": sha256_file(target)}, target.parent / "expansion.json")
    print("EXPANSION_PASS", target, flush=True)


def train(config):
    config = resolve_config(config)
    setup_seed(config["seed"])
    device = choose_device(config["device"])
    run_dir = resolve_path(config["output_root"]) / config["run_name"]
    if (run_dir / "metrics.csv").exists():
        raise FileExistsError(run_dir)
    (run_dir / "vis").mkdir(parents=True, exist_ok=True)
    (run_dir / "diagnostics").mkdir(exist_ok=True)
    v3, params = build_model(config, run_dir, device)
    loss_fn = build_v3_loss(v3, include_rank=False)
    config.update(resolved_loss_config=deepcopy(v3.config["loss_config"]),
                  resolved_v3_checkpoint=str(resolve_path(config["v3_checkpoint"])),
                  expanded_checkpoint_sha256=sha256_file(resolve_path(config["expanded_checkpoint"])),
                  checkpoint_selection="new validation reconstruction MSE; shared across all arms")
    dump_yaml(config, run_dir / "config.yaml")
    write_pipeline_snapshot(config, run_dir, "finetune_content")
    optimizer = torch.optim.AdamW(params, lr=config["learning_rate"], weight_decay=config["weight_decay"])
    initial_atoms = v3.model.vq.codebook.detach().cpu().clone()
    calibration = {d: page_loader(config, d, "train", pages_per_style=config["mapping_pages_per_style"])
                   for d in ("new", "old")}
    validation = {d: page_loader(config, d, "val", pages_per_style=config["val_pages_per_style"])
                  for d in ("new", "old")}
    test = {d: page_loader(config, d, "test", pages_per_style=config["test_pages_per_style"])
            for d in ("new", "old")}
    initial_mapping = None
    ema_replacements = 0
    ema_old_replacements = 0

    @torch.no_grad()
    def evaluate(step, full_test=False):
        v3.eval()
        before = _state_snapshot(v3.model)
        observed = {d: collect(v3, loss_fn, calibration[d], 16 if d == "new" else 0)
                    for d in ("new", "old")}
        mapping = maps_from_counts(np.asarray(observed["new"]["counts"]) + np.asarray(observed["old"]["counts"]))
        payload = {"step": step, "mapping": mapping}
        for split_name, loaders in (("val", validation), ("test", test)):
            if split_name == "test" and not full_test:
                continue
            measured = {d: collect(v3, loss_fn, loaders[d], 16 if d == "new" else 0) for d in ("new", "old")}
            for d in ("new", "old"):
                key = d if split_name == "val" else f"{d}_test"
                payload[key] = {**score(measured[d], mapping, initial_mapping if d == "old" else None),
                                "losses": measured[d]["losses"], "page_paths": measured[d]["page_paths"]}
                if d == "old" and initial_mapping is None:
                    payload[key]["fixed_old_accuracy"] = score(measured[d], mapping, mapping["code_to_label"])["fixed_old_accuracy"]
            payload["joint" if split_name == "val" else "joint_test"] = joint_health(measured["old"], measured["new"], mapping)
        if _max_state_drift(v3.model, before) != 0:
            raise RuntimeError("Evaluation changed model/VQ/BN state")
        return payload

    def record(payload, new=None, old=None, total=None, grads=None):
        row = {"step": payload["step"], "val_objective": payload["new"]["losses"]["recon_loss"],
               "optim_loss": None if total is None else float(total.detach()),
               "structure_weight": config["finetune_structure_loss_weight"],
               "replay_enabled": config["source_replay_enabled"],
               "optim_weighted_old_loss": None if total is None else (0.0 if old is None else config["replay_loss_weight"] * float(old.losses["total_loss"].detach())),
               "optim_image_count": (0 if total is None else config["new_batch_size"] * 6 * (1 + config["source_replay_enabled"]))}
        for d, output in (("new", new), ("old", old)):
            for key in LOSS_KEYS:
                row[f"optim_{d}_{key}"] = None if total is None else (0.0 if output is None else float(output.losses[key].detach()))
            for key, value in payload[d].items():
                if isinstance(value, (int, float)) or value is None:
                    row[f"{d}_{key}"] = value
            for key in LOSS_KEYS:
                row[f"{d}_{key}"] = payload[d]["losses"][key]
        for key in ("oracle_one_to_one", "code_purity", "majority_recognition", "active_codes", "usage_perplexity", "unused_code_count",
                    "old_slot_active_codes", "new_slot_active_codes"):
            row[f"joint_{key}"] = payload["joint"][key]
        for key in ("mlccr_new", "mlccr_old", "mlccr_all"):
            row[key] = payload["mapping"][key]
        delta = (v3.model.vq.codebook.detach().cpu() - initial_atoms).norm(dim=-1)
        row.update(old_atom_l2=float(delta[:16].mean()), new_atom_l2=float(delta[16:].mean()))
        row.update(n_codes=config["content_codebook_size"], n_labels=len(SYMBOLS),
                   overcomplete=config["content_codebook_size"] > len(SYMBOLS))
        row.update(ema_replacements_since_start=ema_replacements,
                   ema_old_slot_replacements_since_start=ema_old_replacements)
        for key in ("encoder_grad_norm", "decoder_grad_norm", "vq_grad_norm"):
            row[key] = 0.0 if grads is None else grads[key]
        if row["vq_grad_norm"] != 0 or any(not math.isfinite(v) for v in row.values() if isinstance(v, float)):
            raise RuntimeError("Invalid gradient or metric")
        append_metrics(run_dir / "metrics.csv", run_dir / "metrics.jsonl", row)
        save_json(payload, run_dir / "diagnostics" / f"step_{payload['step']:08d}.json")
        plot_curves(run_dir)
        return row

    baseline = evaluate(0, full_test=True)
    initial_mapping = baseline["mapping"]["code_to_label"]
    save_json(baseline, run_dir / "baseline.json")
    if not config.get("resume_checkpoint"):
        record(baseline)
    visuals(v3, validation, baseline, run_dir, "baseline")
    start_step, best_value = 0, float("inf")
    if config.get("resume_checkpoint"):
        start_step, best_value = restore_continuation(config, v3, optimizer, run_dir)
        resumed = evaluate(start_step)
        save_json(resumed, run_dir / "resume_evaluation.json")
        record(resumed)
        visuals(v3, validation, resumed, run_dir, f"resume_step_{start_step:08d}")
        # Legacy checkpoints do not contain RNG/sampler cursors. Make the new
        # segment reproducible, without claiming bitwise uninterrupted training.
        setup_seed(config["seed"])
    new_batches = iter_batches_forever(page_loader(config, "new", "train", train=True))
    old_batches = iter_batches_forever(page_loader(config, "old", "train", train=True)) if config["source_replay_enabled"] else None
    for step in range(start_step + 1, config["max_steps"] + 1):
        optimizer.zero_grad(set_to_none=True)
        new_batch = next(new_batches)
        old_batch = next(old_batches) if old_batches is not None else None
        total, new, old = forward_domains(v3, loss_fn, new_batch["images"],
                                          None if old_batch is None else old_batch["images"],
                                          config["replay_loss_weight"],
                                          forward_mode=config["content_forward_mode"])
        if not torch.isfinite(total):
            raise RuntimeError(f"Nonfinite training loss at {step}")
        total.backward()
        # Exactly ONE EMA update per optimizer step, using only observed images.
        replaced = update_image_ema(v3, new, old, record_replacements=True)
        ema_replacements += len(replaced)
        ema_old_replacements += sum(code < 16 for code in replaced)
        if replaced:
            with (run_dir / "ema_replacements.jsonl").open("a") as f:
                f.write(json.dumps({"step": step, "codes": replaced}) + "\n")
        grads = {f"{name}_grad_norm": grad_global_norm(getattr(v3.model, name).parameters())
                 for name in ("encoder", "decoder", "vq")}
        optimizer.step()
        if step not in (start_step + 1, config["max_steps"]) and step % config["eval_interval"] and step % config["visual_interval"]:
            continue
        payload = evaluate(step)
        row = record(payload, new, old, total, grads)
        state = _move_to_cpu(dict(step=step, v3_model=v3.model.state_dict(), optimizer=optimizer.state_dict(),
                                  config=config, val_objective=row["val_objective"]))
        torch.save(state, run_dir / "latest.pt")
        if row["val_objective"] < best_value:
            best_value = row["val_objective"]
            torch.save(state, run_dir / "best_1.pt")
        if step % config["visual_interval"] == 0 or step == config["max_steps"]:
            visuals(v3, validation, payload, run_dir, f"step_{step:08d}")
        print(f"step={step} loss={float(total):.6f} new={row['new_accuracy']:.4f} old={row['old_accuracy']:.4f} "
              f"joint_purity={row['joint_code_purity']:.4f} joint_majority={row['joint_majority_recognition']:.4f} "
              f"active={row['joint_active_codes']}/{row['n_codes']}", flush=True)
    final = evaluate(config["max_steps"], full_test=True)
    save_json(final, run_dir / "final_evaluation.json")
    visuals(v3, validation, final, run_dir, f"final_step_{config['max_steps']:08d}")
    checkpoint = torch.load(run_dir / "best_1.pt", map_location=device, weights_only=False)
    v3.model.load_state_dict(checkpoint["v3_model"], strict=True)
    best = evaluate(checkpoint["step"], full_test=True)
    visuals(v3, validation, best, run_dir, f"best_step_{checkpoint['step']:08d}")
    save_json(best, run_dir / "best_1_evaluation.json")
    save_json(dict(run_name=config["run_name"], adaptation_mode=config["adaptation_mode"],
                   start_step=start_step, additional_steps=config["max_steps"] - start_step,
                   resume_checkpoint=config.get("resume_checkpoint"),
                   baseline=baseline, best=best, final=final, best_step=checkpoint["step"],
                   best_label_free_val_objective=best_value), run_dir / "adaptation_summary.json")
    print(f"Completed {config['max_steps']} steps; best step={checkpoint['step']}; run={run_dir}", flush=True)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--config", required=True)
    parser.add_argument("--prepare", action="store_true")
    parser.add_argument("--run_name")
    parser.add_argument("--max_steps", type=int)
    parser.add_argument("--resume_checkpoint")
    args = parser.parse_args()
    if not os.environ.get("SLURM_JOB_ID"):
        raise RuntimeError("Run on a SLURM compute node, not the login node")
    config = load_yaml(args.config)
    for key in ("run_name", "max_steps", "resume_checkpoint"):
        if getattr(args, key) is not None:
            config[key] = getattr(args, key)
    (prepare if args.prepare else train)(resolve_config(config))


if __name__ == "__main__":
    main()
