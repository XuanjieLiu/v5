from __future__ import annotations

import argparse
import csv
import hashlib
import json
from pathlib import Path

import numpy as np
import torch
import torch.nn.functional as F
from torch.utils.data import DataLoader, Subset

from .data import V3PageDataset, enumerate_int_triplets, iter_batches_forever, make_v3_page_loader
from .eval import estimate_codebook_mapping
from .plus_model import (
    AdditionModel,
    ContentPlusNet,
    IdentityProjector,
    directional_addition_losses,
    scheduled_target_grad_weight,
)
from .train import (
    append_metrics,
    choose_device,
    grad_global_norm,
    resolve_path,
    resolve_v3_checkpoint,
    sample_page_addition_batch,
    setup_seed,
)
from .v3_wrapper import FrozenV3, dump_yaml, load_yaml, save_json


ADAPTATION_MODES = {"zero_shot", "recon_only", "pred_only", "bifoa"}


def sha256_file(path: str | Path) -> str:
    digest = hashlib.sha256()
    with Path(path).open("rb") as handle:
        for chunk in iter(lambda: handle.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def _state_snapshot(module: torch.nn.Module) -> dict[str, torch.Tensor]:
    return {name: value.detach().cpu().clone() for name, value in module.state_dict().items()}


def _move_to_cpu(value):
    if isinstance(value, torch.Tensor):
        return value.detach().cpu()
    if isinstance(value, dict):
        return {key: _move_to_cpu(item) for key, item in value.items()}
    if isinstance(value, list):
        return [_move_to_cpu(item) for item in value]
    if isinstance(value, tuple):
        return tuple(_move_to_cpu(item) for item in value)
    return value


def _max_state_drift(module: torch.nn.Module, initial: dict[str, torch.Tensor]) -> float:
    max_drift = 0.0
    for name, value in module.state_dict().items():
        before = initial[name]
        if torch.is_floating_point(value):
            drift = float((value.detach().cpu() - before).abs().max().item())
            max_drift = max(max_drift, drift)
        elif not torch.equal(value.detach().cpu(), before):
            return float("inf")
    return max_drift


def build_teacher_addition_model(
    v3: FrozenV3,
    checkpoint_path: str | Path,
) -> tuple[AdditionModel, dict, dict]:
    checkpoint_path = resolve_path(checkpoint_path)
    checkpoint = torch.load(checkpoint_path, map_location=v3.device)
    teacher_config = dict(checkpoint.get("config", {}))
    if str(teacher_config.get("operation_space", "identity")) != "identity":
        raise ValueError("AGUSA v1 requires an identity-operation-space teacher.")
    if str(teacher_config.get("plus_operator", "mlp")) != "mlp":
        raise ValueError("AGUSA v1 requires an MLP plus teacher.")
    content_dim = int(teacher_config["content_dim"])
    if content_dim != v3.content_dim:
        raise ValueError(
            f"Teacher content_dim={content_dim} does not match V3 d_emb_c={v3.content_dim}."
        )
    prediction_mode = str(teacher_config.get("prediction_mode", "content"))
    n_codes = int(v3.model.vq.codebook.size(0))
    output_dim = n_codes if prediction_mode == "code_logits" else content_dim
    model = AdditionModel(
        IdentityProjector(content_dim),
        ContentPlusNet(
            content_dim=content_dim,
            hidden_dim=int(teacher_config["plus_hidden_dim"]),
            hidden_layers=int(teacher_config["plus_hidden_layers"]),
            output_dim=output_dim,
        ),
        prediction_mode=prediction_mode,
    ).to(v3.device)
    model.load_state_dict(checkpoint["addition_model"])
    model.eval()
    for param in model.parameters():
        param.requires_grad_(False)
    metadata = {
        "path": str(checkpoint_path),
        "sha256": sha256_file(checkpoint_path),
        "step": int(checkpoint.get("step", 0)),
        "prediction_mode": prediction_mode,
        "content_dim": content_dim,
        "n_codes": n_codes,
        "eval_number_accuracy": checkpoint.get("eval_metrics", {}).get("number_accuracy"),
        "eval_code_accuracy": checkpoint.get("eval_metrics", {}).get("code_accuracy"),
    }
    return model, teacher_config, metadata


def configure_encoder_adaptation(v3: FrozenV3) -> list[torch.nn.Parameter]:
    for param in v3.model.parameters():
        param.requires_grad_(False)
    encoder = v3.model.encoder
    trainable_modules = (encoder.cnn_1, encoder.cnn_2, encoder.linear_1, encoder.linear_c)
    for module in trainable_modules:
        for param in module.parameters():
            param.requires_grad_(True)
    # Eval mode freezes all BatchNorm running statistics while preserving autograd.
    v3.model.eval()
    params = [param for module in trainable_modules for param in module.parameters()]
    if not params:
        raise ValueError("No V3 encoder parameters were selected for adaptation.")
    return params


def encode_with_frozen_vq_ste(
    v3: FrozenV3, images: torch.Tensor
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]:
    """Encode with a fixed hard VQ value and an explicit encoder-side STE."""
    emb_c, emb_s = v3.encode_triplet(images)
    with torch.no_grad():
        hard_vq, indices, _ = v3.quantize_content(
            emb_c.detach(), freeze_codebook=True
        )
    if hard_vq.shape != emb_c.shape:
        raise ValueError(
            "AGUSA v1 expects decoder-space VQ codes to match the content embedding shape."
        )
    content_vq = emb_c + (hard_vq - emb_c).detach()
    return emb_c, emb_s, content_vq, indices


def make_limited_page_loader(
    letter_dir: str | Path,
    *,
    batch_size: int,
    fragment_len: int,
    max_pages: int = 0,
) -> DataLoader:
    dataset = V3PageDataset(
        resolve_path(letter_dir),
        fragment_len=fragment_len,
        n_fragments=26,
        deterministic=True,
        sample_seed=0,
    )
    selected = dataset
    if int(max_pages) > 0:
        selected = Subset(dataset, range(min(int(max_pages), len(dataset))))
    return DataLoader(selected, batch_size=batch_size, shuffle=False, num_workers=0)


@torch.no_grad()
def evaluate_content_recognition(
    v3: FrozenV3,
    letter_dir: str | Path,
    source_code_to_label: dict[int, int],
    *,
    batch_size: int,
    fragment_len: int,
    max_pages: int = 0,
) -> dict:
    loader = make_limited_page_loader(
        letter_dir,
        batch_size=batch_size,
        fragment_len=fragment_len,
        max_pages=max_pages,
    )
    n_codes = int(v3.model.vq.codebook.size(0))
    confusion = torch.zeros(26, 26, dtype=torch.long)
    code_label_counts = torch.zeros(n_codes, 26, dtype=torch.long)
    code_counts = torch.zeros(n_codes, dtype=torch.long)
    per_style: dict[str, dict[str, int]] = {}
    page_records: list[dict] = []
    au_total = au_correct = az_total = az_correct = unknown = 0
    dataset = loader.dataset.dataset if isinstance(loader.dataset, Subset) else loader.dataset
    idx_to_style = {idx: name for name, idx in dataset.style_to_idx.items()}
    for batch in loader:
        images = batch["images"].to(v3.device, non_blocking=True)
        labels = batch["content_labels"].reshape(-1)
        styles = batch["style_labels"].reshape(-1)
        _, _, _, indices, _ = v3.encode_and_quantize(images, freeze_codebook=True)
        indices = indices.reshape(-1).detach().cpu()
        predictions = torch.tensor(
            [source_code_to_label.get(int(code), -1) for code in indices.tolist()],
            dtype=torch.long,
        )
        valid = predictions >= 0
        au = labels <= 20
        au_total += int(au.sum().item())
        au_correct += int(((predictions == labels) & au).sum().item())
        az_total += int(labels.numel())
        az_correct += int((predictions == labels).sum().item())
        unknown += int((~valid).sum().item())
        labels_by_page = labels.reshape(images.size(0), -1)
        predictions_by_page = predictions.reshape(images.size(0), -1)
        for page_idx, page_path in enumerate(batch["page_path"]):
            page_labels = labels_by_page[page_idx]
            page_predictions = predictions_by_page[page_idx]
            page_au = page_labels <= 20
            page_records.append(
                {
                    "page_path": str(page_path),
                    "style": str(batch["style_name"][page_idx]),
                    "au_correct": int(
                        ((page_predictions == page_labels) & page_au).sum().item()
                    ),
                    "au_total": int(page_au.sum().item()),
                    "az_correct": int((page_predictions == page_labels).sum().item()),
                    "az_total": int(page_labels.numel()),
                }
            )
        for code, label in zip(indices.tolist(), labels.tolist()):
            code_counts[int(code)] += 1
            code_label_counts[int(code), int(label)] += 1
        for label, prediction, style_idx in zip(
            labels.tolist(), predictions.tolist(), styles.tolist()
        ):
            style_name = idx_to_style[int(style_idx)]
            row = per_style.setdefault(
                style_name,
                {"au_correct": 0, "au_total": 0, "az_correct": 0, "az_total": 0},
            )
            row["az_total"] += 1
            row["az_correct"] += int(prediction == label)
            if label <= 20:
                row["au_total"] += 1
                row["au_correct"] += int(prediction == label)
            if 0 <= prediction < 26:
                confusion[int(label), int(prediction)] += 1

    total = int(code_counts.sum().item())
    probabilities = code_counts.float() / max(total, 1)
    nonzero = probabilities > 0
    perplexity = float(torch.exp(-(probabilities[nonzero] * probabilities[nonzero].log()).sum()).item())
    try:
        from scipy.optimize import linear_sum_assignment

        rows, cols = linear_sum_assignment(-code_label_counts.numpy())
        oracle_correct = int(code_label_counts.numpy()[rows, cols].sum())
        oracle_accuracy = oracle_correct / max(total, 1)
    except ImportError:
        oracle_accuracy = None
    per_style_metrics = {
        style: {
            **counts,
            "au_accuracy": counts["au_correct"] / max(counts["au_total"], 1),
            "az_accuracy": counts["az_correct"] / max(counts["az_total"], 1),
        }
        for style, counts in sorted(per_style.items())
    }
    return {
        "au_accuracy": au_correct / max(au_total, 1),
        "az_accuracy": az_correct / max(az_total, 1),
        "au_correct": au_correct,
        "au_total": au_total,
        "az_correct": az_correct,
        "az_total": az_total,
        "unknown_prediction_count": unknown,
        "active_codes": int((code_counts > 0).sum().item()),
        "usage_perplexity": perplexity,
        "oracle_one_to_one_accuracy": oracle_accuracy,
        "code_counts": code_counts.tolist(),
        "per_style": per_style_metrics,
        "page_records": page_records,
        "confusion": confusion.tolist(),
    }


@torch.no_grad()
def evaluate_adaptation_objective(
    v3: FrozenV3,
    addition_model: AdditionModel,
    loader,
    triplets: torch.Tensor,
    *,
    mode: str,
    triplets_per_page: int,
    mse_weight: float,
    l1_weight: float,
) -> float:
    total = 0.0
    count = 0
    cuda_devices = []
    if v3.device.type == "cuda":
        cuda_devices = [v3.device.index if v3.device.index is not None else torch.cuda.current_device()]
    with torch.random.fork_rng(devices=cuda_devices):
        torch.manual_seed(7701)
        if v3.device.type == "cuda":
            torch.cuda.manual_seed_all(7701)
        for batch in loader:
            images = batch["images"].to(v3.device, non_blocking=True)
            labels = batch["content_labels"].to(v3.device, non_blocking=True)
            emb_c, emb_s, page_vq, page_indices, _ = v3.encode_and_quantize(
                images, freeze_codebook=True
            )
            if mode == "recon_only":
                recon = v3.reconstruct(page_vq, emb_s.detach())
                value = F.mse_loss(recon, images)
                batch_count = int(images.size(0))
            else:
                content_vq, _, _ = sample_page_addition_batch(
                    content_vq=page_vq,
                    target_indices=page_indices,
                    content_labels=labels,
                    triplets=triplets,
                    triplets_per_page=triplets_per_page,
                )
                _, pred_vq, _, _ = addition_model.plus_content(
                    v3, content_vq[:, 0], content_vq[:, 1], freeze_codebook=True
                )
                losses = directional_addition_losses(
                    pred_vq,
                    content_vq[:, 2],
                    mse_weight=mse_weight,
                    l1_weight=l1_weight,
                    target_grad_weight=0.0,
                )
                value = losses["pred_loss"]
                batch_count = int(content_vq.size(0))
            total += float(value.item()) * batch_count
            count += batch_count
    return total / max(count, 1)


def write_confusion(path: Path, confusion: list[list[int]], title: str) -> None:
    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    matrix = np.asarray(confusion)
    fig, ax = plt.subplots(figsize=(8, 7))
    image = ax.imshow(matrix, cmap="Blues", interpolation="nearest")
    ax.set_title(title)
    ax.set_xlabel("Predicted letter")
    ax.set_ylabel("True letter")
    ax.set_xticks(range(26), [chr(ord("A") + i) for i in range(26)], fontsize=7)
    ax.set_yticks(range(26), [chr(ord("A") + i) for i in range(26)], fontsize=7)
    fig.colorbar(image, ax=ax, fraction=0.046, pad=0.04)
    fig.tight_layout()
    fig.savefig(path, dpi=180)
    plt.close(fig)


def write_adaptation_curves(metrics_csv: Path, output_path: Path) -> None:
    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    with metrics_csv.open(newline="", encoding="utf-8") as handle:
        rows = list(csv.DictReader(handle))
    if not rows:
        return
    steps = [int(row["step"]) for row in rows]
    fig, axes = plt.subplots(1, 3, figsize=(15, 4.2))
    axes[0].plot(steps, [float(row["val_objective"]) for row in rows])
    axes[0].set_title("Label-free validation objective")
    axes[1].plot(steps, [float(row["val_au_accuracy"]) for row in rows], label="A-U")
    axes[1].plot(steps, [float(row["val_az_accuracy"]) for row in rows], label="A-Z")
    axes[1].set_title("OOD validation recognition")
    axes[1].legend()
    axes[2].plot(steps, [float(row["effective_target_grad_weight"]) for row in rows])
    axes[2].set_title("Target-gradient schedule")
    for axis in axes:
        axis.set_xlabel("Step")
        axis.grid(alpha=0.25)
    fig.tight_layout()
    fig.savefig(output_path, dpi=180)
    plt.close(fig)


def _flatten_content(prefix: str, payload: dict) -> dict:
    return {
        f"{prefix}_au_accuracy": payload["au_accuracy"],
        f"{prefix}_az_accuracy": payload["az_accuracy"],
        f"{prefix}_active_codes": payload["active_codes"],
        f"{prefix}_usage_perplexity": payload["usage_perplexity"],
        f"{prefix}_oracle_one_to_one_accuracy": payload["oracle_one_to_one_accuracy"],
    }


def adapt(config: dict) -> Path:
    config = dict(config)
    setup_seed(int(config["seed"]))
    device = choose_device(str(config.get("device", "cuda")))
    mode = str(config["adaptation_mode"])
    if mode not in ADAPTATION_MODES:
        raise ValueError(f"adaptation_mode must be one of {sorted(ADAPTATION_MODES)}")
    if mode == "pred_only" and float(config.get("target_grad_weight", 0.0)) != 0.0:
        raise ValueError("pred_only requires target_grad_weight: 0.0")
    if mode == "bifoa" and float(config.get("target_grad_weight", 0.0)) <= 0.0:
        raise ValueError("bifoa requires target_grad_weight > 0")

    run_dir = resolve_path(config["output_root"]) / str(config["run_name"])
    run_dir.mkdir(parents=True, exist_ok=True)
    (run_dir / "vis").mkdir(exist_ok=True)
    v3_config_path, v3_checkpoint_path = resolve_v3_checkpoint(
        config["v3_config"], config["v3_checkpoint"]
    )
    v3 = FrozenV3(
        v3_root=resolve_path(config["v3_root"]),
        v3_config_path=v3_config_path,
        v3_checkpoint_path=v3_checkpoint_path,
        device=device,
        trainable=False,
        freeze_codebook=True,
    )
    if int(config["content_dim"]) != v3.content_dim:
        raise ValueError("Configured content_dim does not match the source V3.")
    source_plus_checkpoint = config.get("source_plus_checkpoint")
    if not source_plus_checkpoint:
        raise ValueError("source_plus_checkpoint must point to a pretrained plus checkpoint.")
    addition_model, _, teacher_metadata = build_teacher_addition_model(
        v3, source_plus_checkpoint
    )
    if bool(config.get("enforce_teacher_gate", True)) and mode != "zero_shot":
        teacher_number_accuracy = teacher_metadata["eval_number_accuracy"]
        teacher_code_accuracy = teacher_metadata["eval_code_accuracy"]
        if teacher_number_accuracy is None or teacher_code_accuracy is None:
            raise RuntimeError("Teacher checkpoint does not contain evaluation accuracy metrics.")
        number_min = float(config.get("teacher_number_accuracy_min", 0.60))
        code_min = float(config.get("teacher_code_accuracy_min", 0.50))
        if float(teacher_number_accuracy) < number_min or float(teacher_code_accuracy) < code_min:
            raise RuntimeError(
                "Teacher gate failed: "
                f"number_accuracy={float(teacher_number_accuracy):.4f} < {number_min:.4f} or "
                f"code_accuracy={float(teacher_code_accuracy):.4f} < {code_min:.4f}."
            )
    config.update(
        {
            "resolved_run_dir": str(run_dir),
            "resolved_v3_config": str(v3_config_path),
            "resolved_v3_checkpoint": str(v3_checkpoint_path),
            "resolved_v3_checkpoint_sha256": sha256_file(v3_checkpoint_path),
            "resolved_teacher": teacher_metadata,
        }
    )
    dump_yaml(config, run_dir / "config.yaml")

    mapping = estimate_codebook_mapping(
        v3,
        resolve_path(config["source_mapping_dir"]),
        batch_size=int(config.get("mapping_batch_size", 128)),
        fragment_len=int(config["fragment_len"]),
        max_pages=int(config["mapping_max_pages"]),
    )
    save_json(mapping, run_dir / "source_code_to_letter_mapping.json")
    source_code_to_label = {int(code): int(label) for code, label in mapping["code_to_label"].items()}

    recognition_kwargs = {
        "source_code_to_label": source_code_to_label,
        "batch_size": int(config["eval_batch_size"]),
        "fragment_len": int(config["fragment_len"]),
    }
    baseline_ood_val = evaluate_content_recognition(
        v3, config["ood_val_dir"], max_pages=int(config.get("val_max_pages", 0)), **recognition_kwargs
    )
    baseline_ood_test = evaluate_content_recognition(
        v3, config["ood_test_dir"], max_pages=0, **recognition_kwargs
    )
    baseline_seen_test = evaluate_content_recognition(
        v3,
        config["seen_test_dir"],
        max_pages=int(config.get("seen_test_max_pages", 0)),
        **recognition_kwargs,
    )
    baseline = {
        "ood_val": baseline_ood_val,
        "ood_test": baseline_ood_test,
        "seen_test": baseline_seen_test,
    }
    save_json(baseline, run_dir / "baseline.json")
    write_confusion(
        run_dir / "vis" / "ood_confusion_baseline.png",
        baseline_ood_test["confusion"],
        "AGUSA OOD baseline",
    )
    if bool(config.get("enforce_baseline_gate", True)) and mode != "zero_shot":
        baseline_acc = float(baseline_ood_test["au_accuracy"])
        lower = float(config.get("baseline_accuracy_min", 0.3))
        upper = float(config.get("baseline_accuracy_max", 0.9))
        if not lower <= baseline_acc <= upper:
            raise RuntimeError(
                f"OOD baseline A-U accuracy {baseline_acc:.4f} is outside [{lower}, {upper}]."
            )

    if mode == "zero_shot":
        summary = {
            "adaptation_mode": mode,
            "baseline": baseline,
            "final": baseline,
            "delta_ood_test_au": 0.0,
            "teacher": teacher_metadata,
        }
        save_json(summary, run_dir / "adaptation_summary.json")
        return run_dir

    trainable_params = configure_encoder_adaptation(v3)
    optimizer = torch.optim.AdamW(
        trainable_params,
        lr=float(config["encoder_learning_rate"]),
        weight_decay=float(config.get("encoder_weight_decay", 0.0)),
    )
    train_loader = make_v3_page_loader(
        resolve_path(config["ood_adapt_dir"]),
        batch_size=int(config["batch_size"]),
        fragment_len=int(config["fragment_len"]),
        n_fragments=26,
        deterministic=False,
        sample_seed=int(config["seed"]),
        shuffle=True,
        num_workers=int(config["num_workers"]),
        pin_memory=bool(config.get("pin_memory", False)),
        prefetch_factor=config.get("dataloader_prefetch_factor"),
    )
    val_loader = make_limited_page_loader(
        config["ood_val_dir"],
        batch_size=int(config["eval_page_batch_size"]),
        fragment_len=int(config["fragment_len"]),
        max_pages=int(config.get("val_max_pages", 0)),
    )
    train_iter = iter_batches_forever(train_loader)
    triplets = torch.tensor(
        enumerate_int_triplets(0, 20), dtype=torch.long, device=device
    )
    initial_codebook = v3.model.vq.codebook.detach().cpu().clone()
    initial_plus = _state_snapshot(addition_model)
    metrics_csv = run_dir / "metrics.csv"
    metrics_jsonl = run_dir / "metrics.jsonl"
    best_value = float("inf")
    max_steps = int(config["max_steps"])
    eval_interval = int(config["eval_interval"])

    for step in range(1, max_steps + 1):
        v3.model.eval()
        addition_model.eval()
        batch = next(train_iter)
        images = batch["images"].to(device, non_blocking=True)
        labels = batch["content_labels"].to(device, non_blocking=True)
        emb_c, emb_s, page_vq, page_indices = encode_with_frozen_vq_ste(v3, images)
        zero = torch.zeros((), device=device)
        pred_mse = pred_l1 = target_mse = target_l1 = zero
        effective_target_weight = 0.0
        if mode == "recon_only":
            recon = v3.reconstruct(page_vq, emb_s.detach())
            loss = F.mse_loss(recon, images)
            recon_loss = loss
            pred_direction_loss = target_direction_loss = zero
        else:
            content_vq, _, _ = sample_page_addition_batch(
                content_vq=page_vq,
                target_indices=page_indices,
                content_labels=labels,
                triplets=triplets,
                triplets_per_page=int(config["addition_triplets_per_page"]),
            )
            _, pred_vq, _, _ = addition_model.plus_content(
                v3, content_vq[:, 0], content_vq[:, 1], freeze_codebook=True
            )
            if mode == "bifoa":
                effective_target_weight = scheduled_target_grad_weight(
                    float(config["target_grad_weight"]),
                    step,
                    int(config["target_grad_start_step"]),
                    int(config["target_grad_warmup_steps"]),
                )
            losses = directional_addition_losses(
                pred_vq,
                content_vq[:, 2],
                mse_weight=float(config["plus_loss_weight"]),
                l1_weight=float(config["plus_l1_loss_weight"]),
                target_grad_weight=effective_target_weight,
            )
            pred_mse = losses["pred_mse"]
            pred_l1 = losses["pred_l1"]
            target_mse = losses["target_mse"]
            target_l1 = losses["target_l1"]
            pred_direction_loss = losses["pred_loss"]
            target_direction_loss = losses["target_loss"]
            loss = pred_direction_loss + target_direction_loss
            recon_loss = zero

        optimizer.zero_grad(set_to_none=True)
        loss.backward()
        encoder_grad_norm = grad_global_norm(trainable_params)
        plus_grad_norm = grad_global_norm(addition_model.parameters())
        optimizer.step()

        if step == 1 or step % eval_interval == 0 or step == max_steps:
            val_objective = evaluate_adaptation_objective(
                v3,
                addition_model,
                val_loader,
                triplets,
                mode=mode,
                triplets_per_page=int(config["addition_triplets_per_page"]),
                mse_weight=float(config["plus_loss_weight"]),
                l1_weight=float(config["plus_l1_loss_weight"]),
            )
            val_recognition = evaluate_content_recognition(
                v3,
                config["ood_val_dir"],
                max_pages=int(config.get("val_max_pages", 0)),
                **recognition_kwargs,
            )
            codebook_drift = float(
                (v3.model.vq.codebook.detach().cpu() - initial_codebook).abs().max().item()
            )
            plus_drift = _max_state_drift(addition_model, initial_plus)
            row = {
                "step": step,
                "optim_loss": float(loss.item()),
                "optim_pred_mse_loss": float(pred_mse.item()),
                "optim_pred_l1_loss": float(pred_l1.item()),
                "optim_pred_direction_loss": float(pred_direction_loss.item()),
                "optim_target_mse_loss": float(target_mse.item()),
                "optim_target_l1_loss": float(target_l1.item()),
                "optim_target_direction_loss": float(target_direction_loss.item()),
                "optim_recon_loss": float(recon_loss.item()),
                "effective_target_grad_weight": effective_target_weight,
                "encoder_grad_norm": encoder_grad_norm,
                "plus_grad_norm": plus_grad_norm,
                "codebook_max_abs_drift": codebook_drift,
                "plus_max_abs_drift": plus_drift,
                "val_objective": val_objective,
                **_flatten_content("val", val_recognition),
            }
            append_metrics(metrics_csv, metrics_jsonl, row)
            state = _move_to_cpu({
                "step": step,
                "v3_model": v3.model.state_dict(),
                "optimizer": optimizer.state_dict(),
                "config": config,
                "val_objective": val_objective,
                "teacher": teacher_metadata,
            })
            torch.save(state, run_dir / "latest.pt")
            if val_objective < best_value:
                best_value = val_objective
                torch.save(state, run_dir / "best_1.pt")
            write_adaptation_curves(metrics_csv, run_dir / "vis" / "adaptation_curves.png")
            print(
                f"step={step} mode={mode} loss={loss.item():.6f} "
                f"val_objective={val_objective:.6f} "
                f"val_au_acc={val_recognition['au_accuracy']:.4f} "
                f"target_w={effective_target_weight:.4f} "
                f"encoder_grad={encoder_grad_norm:.4f} "
                f"plus_drift={plus_drift:.3g} codebook_drift={codebook_drift:.3g}"
            )

    final_ood_test = evaluate_content_recognition(
        v3, config["ood_test_dir"], max_pages=0, **recognition_kwargs
    )
    final_seen_test = evaluate_content_recognition(
        v3,
        config["seen_test_dir"],
        max_pages=int(config.get("seen_test_max_pages", 0)),
        **recognition_kwargs,
    )
    final = {"ood_test": final_ood_test, "seen_test": final_seen_test}
    write_confusion(
        run_dir / "vis" / "ood_confusion_final.png",
        final_ood_test["confusion"],
        f"AGUSA OOD final: {mode}",
    )
    summary = {
        "adaptation_mode": mode,
        "baseline": baseline,
        "final": final,
        "delta_ood_test_au": final_ood_test["au_accuracy"] - baseline_ood_test["au_accuracy"],
        "delta_ood_test_az": final_ood_test["az_accuracy"] - baseline_ood_test["az_accuracy"],
        "seen_retention_delta_au": final_seen_test["au_accuracy"] - baseline_seen_test["au_accuracy"],
        "teacher": teacher_metadata,
        "best_label_free_val_objective": best_value,
        "codebook_max_abs_drift": float(
            (v3.model.vq.codebook.detach().cpu() - initial_codebook).abs().max().item()
        ),
        "plus_max_abs_drift": _max_state_drift(addition_model, initial_plus),
    }
    save_json(summary, run_dir / "adaptation_summary.json")
    return run_dir


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--config", required=True)
    parser.add_argument("--run_name", default=None)
    parser.add_argument("--source_plus_checkpoint", default=None)
    parser.add_argument("--adaptation_mode", choices=sorted(ADAPTATION_MODES), default=None)
    parser.add_argument("--max_steps", type=int, default=None)
    parser.add_argument("--eval_interval", type=int, default=None)
    parser.add_argument("--seed", type=int, default=None)
    parser.add_argument("--device", default=None)
    parser.add_argument("--ood_adapt_dir", default=None)
    parser.add_argument("--ood_val_dir", default=None)
    parser.add_argument("--ood_test_dir", default=None)
    parser.add_argument("--val_max_pages", type=int, default=None)
    parser.add_argument("--mapping_max_pages", type=int, default=None)
    parser.add_argument("--seen_test_max_pages", type=int, default=None)
    parser.add_argument("--target_grad_weight", type=float, default=None)
    parser.add_argument("--target_grad_start_step", type=int, default=None)
    parser.add_argument("--target_grad_warmup_steps", type=int, default=None)
    parser.add_argument("--disable_teacher_gate", action="store_true")
    parser.add_argument("--disable_baseline_gate", action="store_true")
    args = parser.parse_args()
    config = load_yaml(args.config)
    for key in (
        "run_name",
        "source_plus_checkpoint",
        "adaptation_mode",
        "max_steps",
        "eval_interval",
        "seed",
        "device",
        "ood_adapt_dir",
        "ood_val_dir",
        "ood_test_dir",
        "val_max_pages",
        "mapping_max_pages",
        "seen_test_max_pages",
        "target_grad_weight",
        "target_grad_start_step",
        "target_grad_warmup_steps",
    ):
        value = getattr(args, key)
        if value is not None:
            config[key] = value
    if args.disable_baseline_gate:
        config["enforce_baseline_gate"] = False
    if args.disable_teacher_gate:
        config["enforce_teacher_gate"] = False
    run_dir = adapt(config)
    print(f"Run saved to {run_dir}")


if __name__ == "__main__":
    main()
