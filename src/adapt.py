from __future__ import annotations

import argparse
import csv
import hashlib
import json
import math
from pathlib import Path

import numpy as np
import torch
import torch.nn.functional as F
from torch.utils.data import DataLoader, Subset

from .adaptation_visuals import (
    adaptation_visual_tag,
    should_write_periodic_visual,
    write_adaptation_visual_bundle,
)
from .data import (
    V3PageDataset,
    enumerate_int_triplets,
    iter_batches_forever,
    make_v3_page_loader,
    normalize_content_symbols,
)
from .eval import (
    compare_code_majority_mappings,
    estimate_codebook_mapping,
    evaluate_label_majority_code_arithmetic,
    label_majority_codes_from_mapping,
    majority_label_code_consistency_metrics,
)
from .plus_model import (
    AdditionModel,
    ContentPlusNet,
    IdentityProjector,
)
from .objectives import (
    adaptation_prediction_losses,
    combine_ood_objective,
    ood_self_reconstruction_loss,
    predicted_image_reconstruction_loss,
    triplet_self_reconstruction_loss,
    triplet_v3_structure_losses,
)
from .pipelines.catalog import (
    ADAPTATION_MODES,
    ADAPTATION_PREDICTION_LOSSES,
    V3_ADAPTATION_SCOPES,
    write_pipeline_snapshot,
)
from .pipelines.adaptation import (
    AdaptationBatchConfig,
    forward_adaptation_batch,
)
from .pipelines.common import (
    encode_with_vq_ste,
    forward_v3_page,
    gather_page_triplet_values,
    sample_page_addition_positions,
)
from .train import (
    append_metrics,
    build_v3_loss,
    choose_device,
    evaluate_v3_page_loss,
    flatten_v3_losses,
    grad_global_norm,
    resolve_path,
    resolve_v3_checkpoint,
    setup_seed,
)
from .v3_wrapper import FrozenV3, dump_yaml, load_yaml, save_json
from .visualize import plot_loss_curves
from .finetune_visuals import recognition_limits


def sha256_file(path: str | Path) -> str:
    digest = hashlib.sha256()
    with Path(path).open("rb") as handle:
        for chunk in iter(lambda: handle.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def _state_snapshot(module: torch.nn.Module) -> dict[str, torch.Tensor]:
    return {name: value.detach().cpu().clone() for name, value in module.state_dict().items()}


def _parameter_snapshot(module: torch.nn.Module) -> dict[str, torch.Tensor]:
    return {
        name: value.detach().cpu().clone()
        for name, value in module.named_parameters()
    }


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


def _parameter_drift_stats(
    module: torch.nn.Module, initial: dict[str, torch.Tensor]
) -> dict[str, float]:
    squared_delta = 0.0
    squared_initial = 0.0
    count = 0
    max_abs = 0.0
    for name, value in module.named_parameters():
        before = initial[name]
        delta = value.detach().cpu() - before
        squared_delta += float(delta.double().pow(2).sum().item())
        squared_initial += float(before.double().pow(2).sum().item())
        count += int(delta.numel())
        max_abs = max(max_abs, float(delta.abs().max().item()))
    return {
        "max_abs": max_abs,
        "rms": (squared_delta / max(count, 1)) ** 0.5,
        "relative_l2": (squared_delta / max(squared_initial, 1e-24)) ** 0.5,
    }


def _tensor_drift_stats(value: torch.Tensor, initial: torch.Tensor) -> dict[str, float]:
    delta = value.detach().cpu() - initial
    flat_delta = delta.double().reshape(-1)
    flat_initial = initial.double().reshape(-1)
    per_item = delta.double().reshape(delta.size(0), -1).norm(dim=1)
    return {
        "max_abs": float(delta.abs().max().item()),
        "rms": float(flat_delta.pow(2).mean().sqrt().item()),
        "relative_l2": float(
            flat_delta.norm().div(flat_initial.norm().clamp_min(1e-12)).item()
        ),
        "mean_item_l2": float(per_item.mean().item()),
        "max_item_l2": float(per_item.max().item()),
    }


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


def load_adaptation_resume(
    checkpoint_path: str | Path,
    *,
    v3: FrozenV3,
    addition_model: AdditionModel,
    optimizer: torch.optim.Optimizer,
    resume_optimizer: bool,
) -> dict:
    checkpoint_path = resolve_path(checkpoint_path)
    checkpoint = torch.load(checkpoint_path, map_location=v3.device)
    if "v3_model" not in checkpoint:
        raise ValueError(f"Adaptation checkpoint has no v3_model: {checkpoint_path}")
    v3.model.load_state_dict(checkpoint["v3_model"])
    if "addition_model" in checkpoint:
        addition_model.load_state_dict(checkpoint["addition_model"])
    if resume_optimizer:
        if "optimizer" not in checkpoint:
            raise ValueError(
                f"resume_optimizer=true but checkpoint has no optimizer: {checkpoint_path}"
            )
        optimizer.load_state_dict(checkpoint["optimizer"])
    return checkpoint


def configure_v3_adaptation(
    v3: FrozenV3,
    addition_model: AdditionModel,
    *,
    scope: str,
    train_plus: bool,
    freeze_vq_parameters: bool = False,
) -> tuple[list[torch.nn.Parameter], list[torch.nn.Parameter]]:
    if scope not in V3_ADAPTATION_SCOPES:
        raise ValueError(
            f"v3_adaptation_scope must be one of {sorted(V3_ADAPTATION_SCOPES)}"
        )
    for param in v3.model.parameters():
        param.requires_grad_(False)
    if scope == "full_v3":
        selected = list(v3.model.parameters())
    elif scope == "encoder":
        selected = list(v3.model.encoder.parameters())
    else:
        encoder = v3.model.encoder
        modules = (encoder.cnn_1, encoder.cnn_2, encoder.linear_1, encoder.linear_c)
        selected = [param for module in modules for param in module.parameters()]
    for param in selected:
        param.requires_grad_(True)
    if freeze_vq_parameters:
        for param in v3.model.vq.parameters():
            param.requires_grad_(False)

    for param in addition_model.parameters():
        param.requires_grad_(bool(train_plus))
    v3.model.eval()
    addition_model.train(bool(train_plus))
    v3_params = [param for param in v3.model.parameters() if param.requires_grad]
    plus_params = [param for param in addition_model.parameters() if param.requires_grad]
    if not v3_params:
        raise ValueError("No V3 parameters were selected for adaptation.")
    if train_plus and not plus_params:
        raise ValueError("train_plus_during_adaptation=true but the teacher has no parameters.")
    return v3_params, plus_params


def build_adaptation_optimizer_groups(v3, v3_params, plus_params, config):
    """Preserve legacy grouping unless a decoder learning rate is explicit."""
    learning_rate = float(config.get(
        "v3_adaptation_learning_rate", config.get("encoder_learning_rate", 3e-6)
    ))
    weight_decay = float(config.get(
        "v3_adaptation_weight_decay", config.get("encoder_weight_decay", 0.0)
    ))
    decoder_lr = config.get("decoder_adaptation_learning_rate")
    groups = []
    remaining = list(v3_params)
    if decoder_lr is not None:
        decoder_ids = {id(p) for p in v3.model.decoder.parameters()}
        decoder_params = [p for p in remaining if id(p) in decoder_ids]
        remaining = [p for p in remaining if id(p) not in decoder_ids]
        if not decoder_params:
            raise ValueError("decoder_adaptation_learning_rate requires trainable decoder parameters.")
        groups.append({"name": "decoder", "params": decoder_params,
                       "lr": float(decoder_lr), "weight_decay": weight_decay})
    if remaining:
        groups.insert(0, {"name": "v3", "params": remaining,
                          "lr": learning_rate, "weight_decay": weight_decay})
    if plus_params:
        groups.append({"name": "plus", "params": plus_params,
                       "lr": float(config.get("plus_adaptation_learning_rate", 1e-5)),
                       "weight_decay": float(config.get("plus_adaptation_weight_decay", 0.0))})
    for group in groups:
        if not math.isfinite(group["lr"]) or group["lr"] <= 0:
            raise ValueError(f"{group['name']} learning rate must be finite and positive.")
    return groups


def configure_encoder_adaptation(v3: FrozenV3) -> list[torch.nn.Parameter]:
    """Backward-compatible content-path selector used by older callers."""
    encoder = v3.model.encoder
    for param in v3.model.parameters():
        param.requires_grad_(False)
    modules = (encoder.cnn_1, encoder.cnn_2, encoder.linear_1, encoder.linear_c)
    for module in modules:
        for param in module.parameters():
            param.requires_grad_(True)
    v3.model.eval()
    return [param for module in modules for param in module.parameters()]


def encode_with_frozen_vq_ste(
    v3: FrozenV3, images: torch.Tensor
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]:
    return encode_with_vq_ste(v3, images, freeze_codebook=True)


def make_limited_page_loader(
    letter_dir: str | Path,
    *,
    batch_size: int,
    fragment_len: int,
    n_fragments: int = 26,
    content_symbols: str | None = None,
    max_pages: int = 0,
) -> DataLoader:
    dataset = V3PageDataset(
        resolve_path(letter_dir),
        fragment_len=fragment_len,
        n_fragments=n_fragments,
        deterministic=True,
        sample_seed=0,
        content_symbols=content_symbols,
    )
    selected = dataset
    if int(max_pages) > 0:
        selected = Subset(dataset, range(min(int(max_pages), len(dataset))))
    return DataLoader(selected, batch_size=batch_size, shuffle=False, num_workers=0)


@torch.no_grad()
def collect_page_code_indices(v3: FrozenV3, loader) -> torch.Tensor:
    was_training = v3.model.training
    v3.model.eval()
    indices = []
    for batch in loader:
        images = batch["images"].to(v3.device, non_blocking=True)
        _, _, _, page_indices, _ = v3.encode_and_quantize(
            images, freeze_codebook=True
        )
        indices.append(page_indices.reshape(-1).detach().cpu())
    v3.model.train(was_training)
    if not indices:
        return torch.empty(0, dtype=torch.long)
    return torch.cat(indices)


def assignment_agreement(reference: torch.Tensor, current: torch.Tensor) -> float:
    if reference.shape != current.shape:
        raise ValueError(
            f"Assignment shapes differ: {tuple(reference.shape)} vs {tuple(current.shape)}"
        )
    if reference.numel() == 0:
        return 0.0
    return float((reference == current).float().mean().item())


def set_source_replay_train_mode(
    v3: FrozenV3, addition_model: AdditionModel, *, train_plus: bool
) -> None:
    v3.model.train()
    addition_model.train(train_plus)


def set_ood_adaptation_mode(
    v3: FrozenV3,
    addition_model: AdditionModel,
    *,
    train_plus: bool,
    update_codebook: bool,
) -> None:
    # OOD pages must not rewrite BatchNorm statistics. The VQ module may be
    # selectively put in train mode for an explicit EMA-update ablation.
    v3.model.eval()
    if update_codebook:
        v3.model.vq.train()
    addition_model.train(train_plus)


def addition_accuracy_metrics(
    pred_indices: torch.Tensor,
    target_indices: torch.Tensor,
    target_numbers: torch.Tensor,
    current_code_to_label: dict[int, int],
    fixed_code_to_label: dict[int, int] | None = None,
) -> dict[str, int]:
    pred_indices = pred_indices.reshape(-1).detach().cpu()
    target_indices = target_indices.reshape(-1).detach().cpu()
    target_numbers = target_numbers.reshape(-1).detach().cpu()
    predicted_numbers = torch.tensor(
        [current_code_to_label.get(int(code), -1) for code in pred_indices.tolist()],
        dtype=torch.long,
    )
    fixed_mapping = (
        current_code_to_label
        if fixed_code_to_label is None
        else fixed_code_to_label
    )
    fixed_predicted_numbers = torch.tensor(
        [fixed_mapping.get(int(code), -1) for code in pred_indices.tolist()],
        dtype=torch.long,
    )
    return {
        "number_correct": int((predicted_numbers == target_numbers).sum().item()),
        "fixed_number_correct": int(
            (fixed_predicted_numbers == target_numbers).sum().item()
        ),
        "exact_code_correct": int((pred_indices == target_indices).sum().item()),
        "count": int(pred_indices.numel()),
    }


@torch.no_grad()
def evaluate_content_recognition(
    v3: FrozenV3,
    letter_dir: str | Path,
    current_code_to_label: dict[int, int],
    *,
    batch_size: int,
    fragment_len: int,
    content_symbols: str | None = None,
    operation_label_count: int = 21,
    max_pages: int = 0,
    fixed_code_to_label: dict[int, int] | None = None,
    page_loader=None,
    report_fixed_cells: bool = False,
) -> dict:
    was_training = v3.model.training
    v3.model.eval()
    symbols = normalize_content_symbols(content_symbols)
    label_count = len(symbols)
    operation_label_count = int(operation_label_count)
    if not 1 <= operation_label_count <= label_count:
        raise ValueError(
            "operation_label_count must be within the configured content symbols."
        )
    loader = page_loader if page_loader is not None else make_limited_page_loader(
        letter_dir,
        batch_size=batch_size,
        fragment_len=fragment_len,
        n_fragments=label_count,
        content_symbols=symbols,
        max_pages=max_pages,
    )
    n_codes = int(v3.model.vq.codebook.size(0))
    confusion = torch.zeros(label_count, label_count, dtype=torch.long)
    fixed_confusion = torch.zeros(label_count, label_count, dtype=torch.long)
    code_label_counts = torch.zeros(n_codes, label_count, dtype=torch.long)
    code_counts = torch.zeros(n_codes, dtype=torch.long)
    per_style: dict[str, dict[str, int]] = {}
    fixed_cells = {}
    page_records: list[dict] = []
    operation_total = operation_correct = all_total = all_correct = unknown = 0
    fixed_operation_correct = fixed_all_correct = fixed_unknown = 0
    fixed_mapping = (
        current_code_to_label
        if fixed_code_to_label is None
        else fixed_code_to_label
    )
    dataset = loader.dataset.dataset if isinstance(loader.dataset, Subset) else loader.dataset
    idx_to_style = {idx: name for name, idx in dataset.style_to_idx.items()}
    if report_fixed_cells:
        # Global assignments per parity are diagnostic only. Match the IID pool's
        # sorted style order even on a loader with non-contiguous style ids.
        parity_counts = torch.zeros(2, n_codes, label_count, dtype=torch.long)
        observed = getattr(dataset, "styles", sorted(idx_to_style.values()))
        style_rank = {name: rank for rank, name in enumerate(observed)}
    for batch in loader:
        images = batch["images"].to(v3.device, non_blocking=True)
        labels = batch["content_labels"].reshape(-1)
        styles = batch["style_labels"].reshape(-1)
        _, _, _, indices, _ = v3.encode_and_quantize(images, freeze_codebook=True)
        indices = indices.reshape(-1).detach().cpu()
        if report_fixed_cells:
            ranks = torch.tensor([style_rank[idx_to_style[i]] for i in styles.tolist()])
            parity = (ranks + labels) % 2
            parity_counts.index_put_((parity, indices, labels), torch.ones_like(indices, dtype=torch.long),
                                     accumulate=True)
        predictions = torch.tensor(
            [current_code_to_label.get(int(code), -1) for code in indices.tolist()],
            dtype=torch.long,
        )
        fixed_predictions = torch.tensor(
            [fixed_mapping.get(int(code), -1) for code in indices.tolist()],
            dtype=torch.long,
        )
        valid = predictions >= 0
        operation_mask = labels < operation_label_count
        operation_total += int(operation_mask.sum().item())
        operation_correct += int(
            ((predictions == labels) & operation_mask).sum().item()
        )
        all_total += int(labels.numel())
        all_correct += int((predictions == labels).sum().item())
        unknown += int((~valid).sum().item())
        fixed_valid = fixed_predictions >= 0
        fixed_operation_correct += int(
            ((fixed_predictions == labels) & operation_mask).sum().item()
        )
        fixed_all_correct += int((fixed_predictions == labels).sum().item())
        fixed_unknown += int((~fixed_valid).sum().item())
        labels_by_page = labels.reshape(images.size(0), -1)
        predictions_by_page = predictions.reshape(images.size(0), -1)
        for page_idx, page_path in enumerate(batch["page_path"]):
            page_labels = labels_by_page[page_idx]
            page_predictions = predictions_by_page[page_idx]
            page_operation = page_labels < operation_label_count
            page_records.append(
                {
                    "page_path": str(page_path),
                    "style": str(batch["style_name"][page_idx]),
                    "operation_correct": int(
                        ((page_predictions == page_labels) & page_operation).sum().item()
                    ),
                    "operation_total": int(page_operation.sum().item()),
                    "all_correct": int((page_predictions == page_labels).sum().item()),
                    "all_total": int(page_labels.numel()),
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
                {
                    "operation_correct": 0,
                    "operation_total": 0,
                    "all_correct": 0,
                    "all_total": 0,
                },
            )
            row["all_total"] += 1
            row["all_correct"] += int(prediction == label)
            if label < operation_label_count:
                row["operation_total"] += 1
                row["operation_correct"] += int(prediction == label)
            if 0 <= prediction < label_count:
                confusion[int(label), int(prediction)] += 1
        for label, prediction, style_idx in zip(labels.tolist(), fixed_predictions.tolist(), styles.tolist()):
            if report_fixed_cells:
                style_name = idx_to_style[style_idx]
                if style_name not in fixed_cells:
                    fixed_cells[style_name] = [{"correct": 0, "count": 0} for _ in symbols]
                cell = fixed_cells[style_name][label]
                cell["correct"] += int(label == prediction)
                cell["count"] += 1  # Unmapped predictions count as incorrect.
            if 0 <= prediction < label_count:
                fixed_confusion[int(label), int(prediction)] += 1

    total = int(code_counts.sum().item())
    probabilities = code_counts.float() / max(total, 1)
    nonzero = probabilities > 0
    perplexity = float(
        torch.exp(
            -(probabilities[nonzero] * probabilities[nonzero].log()).sum()
        ).item()
    )
    from .code_metrics import code_semantics
    semantics = code_semantics(code_label_counts.numpy())
    oracle_accuracy = semantics["oracle_one_to_one_accuracy"]
    per_style_metrics = {
        style: {
            **counts,
            "operation_accuracy": counts["operation_correct"]
            / max(counts["operation_total"], 1),
            "all_accuracy": counts["all_correct"] / max(counts["all_total"], 1),
            "au_accuracy": counts["operation_correct"] / max(counts["operation_total"], 1),
            "az_accuracy": counts["all_correct"] / max(counts["all_total"], 1),
        }
        for style, counts in sorted(per_style.items())
    }
    local_code_to_label = {
        int(code): int(code_label_counts[code].argmax().item())
        for code in range(n_codes)
        if int(code_counts[code].item()) > 0
    }
    local_label_to_code = {
        int(label): int(code_label_counts[:, label].argmax().item())
        for label in range(label_count)
        if int(code_label_counts[:, label].sum().item()) > 0
    }
    local_vs_current = compare_code_majority_mappings(
        current_code_to_label, local_code_to_label
    )
    local_vs_fixed = compare_code_majority_mappings(
        fixed_mapping, local_code_to_label
    )
    operation_accuracy = operation_correct / max(operation_total, 1)
    all_accuracy = all_correct / max(all_total, 1)
    fixed_operation_accuracy = fixed_operation_correct / max(operation_total, 1)
    fixed_all_accuracy = fixed_all_correct / max(all_total, 1)
    result = {
        "operation_accuracy": operation_accuracy,
        "all_accuracy": all_accuracy,
        "fixed_operation_accuracy": fixed_operation_accuracy,
        "fixed_all_accuracy": fixed_all_accuracy,
        # Legacy aliases keep old AGUSA runs and plotting tools readable.
        "au_accuracy": operation_accuracy,
        "az_accuracy": all_accuracy,
        "fixed_au_accuracy": fixed_operation_accuracy,
        "fixed_az_accuracy": fixed_all_accuracy,
        "operation_correct": operation_correct,
        "operation_total": operation_total,
        "all_correct": all_correct,
        "all_total": all_total,
        "au_correct": operation_correct,
        "au_total": operation_total,
        "az_correct": all_correct,
        "az_total": all_total,
        "unknown_prediction_count": unknown,
        "fixed_unknown_prediction_count": fixed_unknown,
        "content_symbols": symbols,
        "operation_label_count": operation_label_count,
        "active_codes": int((code_counts > 0).sum().item()),
        "usage_perplexity": perplexity,
        "oracle_one_to_one_accuracy": oracle_accuracy,
        "code_purity": semantics["code_purity"],
        "overcomplete": semantics["overcomplete"],
        "metric_policy": semantics["metric_policy"],
        "local_majority_vs_current_source_agreement": local_vs_current["agreement"],
        "local_majority_vs_fixed_source_agreement": local_vs_fixed["agreement"],
        "local_majority_compared_code_count": local_vs_current[
            "compared_code_count"
        ],
        "code_majority_mapping": local_code_to_label,
        "label_majority_mapping": local_label_to_code,
        "code_counts": code_counts.tolist(),
        "per_style": per_style_metrics,
        "page_records": page_records,
        "confusion": confusion.tolist(),
        "fixed_confusion": fixed_confusion.tolist(),
    }
    if report_fixed_cells:
        result["fixed_by_cell"] = fixed_cells
        result["remapped_by_parity"] = {
            name: {"count": int(table.sum()), "code_label_counts": table.tolist(),
                   **code_semantics(table.numpy())} if table.sum() else None
            for name, table in zip(("even", "odd"), parity_counts)
        }
    v3.model.train(was_training)
    return result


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
    current_code_to_label: dict[int, int],
    label_to_majority_code: dict[int, int],
    fixed_code_to_label: dict[int, int] | None = None,
    prediction_loss_mode: str = "embedding_distance",
    target_vq_ce_weight: float = 0.0,
    pred_commit_weight: float = 0.0,
    ood_self_recon_weight: float = 0.0,
    predicted_image_recon_weight: float = 0.0,
    triplet_self_recon_weight: float = 0.0,
    triplet_v3_structure_weight: float = 0.0,
    v3_loss_fn=None,
) -> dict[str, float | int]:
    was_v3_training = v3.model.training
    was_plus_training = addition_model.training
    v3.model.eval()
    addition_model.eval()
    pred_total = 0.0
    pred_count = 0
    target_vq_ce_total = 0.0
    pred_commit_total = 0.0
    self_recon_total = 0.0
    self_recon_count = 0
    predimg_recon_total = 0.0
    predimg_recon_count = 0
    triplet_recon_total = 0.0
    triplet_recon_count = 0
    triplet_structure_totals = {
        "v3_loss": 0.0,
        "content_loss": 0.0,
        "style_loss": 0.0,
        "sample_loss": 0.0,
        "fragment_loss": 0.0,
    }
    triplet_structure_count = 0
    number_correct = 0
    fixed_number_correct = 0
    exact_code_correct = 0
    addition_count = 0
    sampled_pairs: set[tuple[int, int]] = set()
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
                self_recon_total += float(value.item()) * batch_count
                self_recon_count += batch_count
            else:
                sampled_triplets, positions = sample_page_addition_positions(
                    content_labels=labels,
                    triplets=triplets,
                    triplets_per_page=triplets_per_page,
                )
                gathered_content = gather_page_triplet_values(page_vq, positions).reshape(
                    -1, 3, page_vq.size(-1)
                )
                gathered_indices = gather_page_triplet_values(
                    page_indices, positions
                ).reshape(-1, 3)
                gathered_numbers = sampled_triplets.reshape(-1, 3)
                raw_pred, pred_vq, pred_indices, pred_commit = addition_model.plus_content(
                    v3,
                    gathered_content[:, 0],
                    gathered_content[:, 1],
                    freeze_codebook=True,
                )
                losses = adaptation_prediction_losses(
                    raw_pred,
                    pred_vq,
                    gathered_content[:, 2],
                    gathered_indices[:, 2],
                    loss_mode=prediction_loss_mode,
                    mse_weight=mse_weight,
                    l1_weight=l1_weight,
                    target_grad_weight=0.0,
                    target_vq_ce_weight=target_vq_ce_weight,
                )
                value = losses["pred_loss"]
                batch_count = int(gathered_content.size(0))
                pred_total += float(value.item()) * batch_count
                target_vq_ce_total += (
                    float(losses["target_vq_ce_loss"].item()) * batch_count
                )
                pred_count += batch_count
                pred_commit_total += float(pred_commit.item()) * batch_count
                accuracy = addition_accuracy_metrics(
                    pred_indices,
                    gathered_indices[:, 2],
                    gathered_numbers[:, 2],
                    current_code_to_label,
                    fixed_code_to_label,
                )
                number_correct += accuracy["number_correct"]
                fixed_number_correct += accuracy["fixed_number_correct"]
                exact_code_correct += accuracy["exact_code_correct"]
                addition_count += accuracy["count"]
                sampled_pairs.update(
                    (int(a), int(b)) for a, b in gathered_numbers[:, :2].tolist()
                )

                gathered_images = None
                gathered_styles = None
                if (
                    float(predicted_image_recon_weight) > 0.0
                    or float(triplet_self_recon_weight) > 0.0
                    or float(triplet_v3_structure_weight) > 0.0
                ):
                    gathered_images = gather_page_triplet_values(images, positions)
                    gathered_styles = gather_page_triplet_values(emb_s, positions)

                if float(predicted_image_recon_weight) > 0.0:
                    predimg = predicted_image_reconstruction_loss(
                        v3,
                        pred_vq,
                        gathered_styles[:, :, 2].reshape(-1, emb_s.size(-1)),
                        gathered_images[:, :, 2].reshape(
                            -1, *images.shape[2:]
                        ),
                    )
                    predimg_recon_total += float(predimg.item()) * batch_count
                    predimg_recon_count += batch_count

                triplet_v3_losses = None
                if float(triplet_v3_structure_weight) > 0.0:
                    if v3_loss_fn is None:
                        raise ValueError(
                            "v3_loss_fn is required when triplet V3 structure loss is enabled."
                        )
                    gathered_raw_content = gather_page_triplet_values(
                        emb_c, positions
                    )
                    triplet_v3_losses = triplet_v3_structure_losses(
                        v3,
                        v3_loss_fn,
                        gathered_raw_content.reshape(
                            -1, 3, emb_c.size(-1)
                        ),
                        gathered_content,
                        gathered_styles.reshape(-1, 3, emb_s.size(-1)),
                        gathered_images.reshape(-1, 3, *images.shape[2:]),
                        reconstruct=float(triplet_self_recon_weight) > 0.0,
                    )
                    for key in triplet_structure_totals:
                        triplet_structure_totals[key] += (
                            float(triplet_v3_losses[key].item()) * batch_count
                        )
                    triplet_structure_count += batch_count

                if float(triplet_self_recon_weight) > 0.0:
                    if triplet_v3_losses is not None:
                        triplet_recon = triplet_v3_losses["recon_loss"]
                    else:
                        triplet_recon = triplet_self_reconstruction_loss(
                            v3,
                            gathered_content,
                            gathered_styles.reshape(-1, 3, emb_s.size(-1)),
                            gathered_images.reshape(-1, 3, *images.shape[2:]),
                        )
                    triplet_recon_total += float(triplet_recon.item()) * batch_count
                    triplet_recon_count += batch_count

                if float(ood_self_recon_weight) > 0.0:
                    self_recon = ood_self_reconstruction_loss(
                        v3, page_vq, emb_s, images
                    )
                    page_count = int(images.size(0))
                    self_recon_total += float(self_recon.item()) * page_count
                    self_recon_count += page_count
    label_majority_code_eval = evaluate_label_majority_code_arithmetic(
        addition_model=addition_model,
        v3_wrapper=v3,
        triplets=triplets,
        label_to_code=label_to_majority_code,
    )
    loader_dataset = loader.dataset.dataset if isinstance(loader.dataset, Subset) else loader.dataset
    all_label_count = len(loader_dataset.content_symbols)
    operation_label_count = int(triplets.max().item()) + 1
    mlccr_metrics = majority_label_code_consistency_metrics(
        label_to_code=label_to_majority_code,
        code_to_label=current_code_to_label,
        label_counts=(operation_label_count, all_label_count),
    )
    v3.model.train(was_v3_training)
    addition_model.train(was_plus_training)
    pred_objective = pred_total / max(pred_count, 1)
    target_vq_ce_objective = target_vq_ce_total / max(pred_count, 1)
    pred_commit_objective = pred_commit_total / max(pred_count, 1)
    self_recon_objective = self_recon_total / max(self_recon_count, 1)
    predimg_recon_objective = predimg_recon_total / max(predimg_recon_count, 1)
    triplet_recon_objective = triplet_recon_total / max(triplet_recon_count, 1)
    triplet_structure_objectives = {
        key: value / max(triplet_structure_count, 1)
        for key, value in triplet_structure_totals.items()
    }
    if mode == "recon_only":
        total_objective = self_recon_objective
    else:
        total_objective = combine_ood_objective(
            pred_objective,
            self_recon_objective,
            predimg_recon_objective,
            self_recon_weight=ood_self_recon_weight,
            predicted_image_recon_weight=predicted_image_recon_weight,
        )
        total_objective += (
            float(triplet_self_recon_weight) * triplet_recon_objective
        )
        total_objective += (
            float(triplet_v3_structure_weight)
            * triplet_structure_objectives["v3_loss"]
        )
        total_objective += float(pred_commit_weight) * pred_commit_objective
    return {
        "total_objective": total_objective,
        "pred_direction_objective": pred_objective,
        "target_vq_ce_loss": target_vq_ce_objective,
        "pred_commit_loss": pred_commit_objective,
        "weighted_pred_commit_loss": float(pred_commit_weight) * pred_commit_objective,
        "ood_self_recon_loss": self_recon_objective,
        "predicted_image_recon_loss": predimg_recon_objective,
        "triplet_self_recon_loss": triplet_recon_objective,
        "triplet_v3_structure_loss": triplet_structure_objectives["v3_loss"],
        "triplet_v3_content_loss": triplet_structure_objectives["content_loss"],
        "triplet_v3_style_loss": triplet_structure_objectives["style_loss"],
        "triplet_v3_sample_loss": triplet_structure_objectives["sample_loss"],
        "triplet_v3_fragment_loss": triplet_structure_objectives["fragment_loss"],
        "addition_number_accuracy": number_correct / max(addition_count, 1),
        "addition_fixed_number_accuracy": fixed_number_correct
        / max(addition_count, 1),
        "addition_exact_code_accuracy": exact_code_correct / max(addition_count, 1),
        "addition_count": addition_count,
        "addition_unique_pair_count": len(sampled_pairs),
        **label_majority_code_eval,
        **mlccr_metrics,
    }


def write_confusion(
    path: Path,
    confusion: list[list[int]],
    title: str,
    content_symbols: str | None = None,
) -> None:
    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    symbols = normalize_content_symbols(content_symbols)
    matrix = np.asarray(confusion)
    if matrix.shape != (len(symbols), len(symbols)):
        raise ValueError(
            f"Confusion shape {matrix.shape} does not match {len(symbols)} symbols."
        )
    matching_rate = float(np.trace(matrix) / max(int(matrix.sum()), 1))
    fig, ax = plt.subplots(figsize=(8, 7))
    image = ax.imshow(matrix, cmap="Blues", interpolation="nearest")
    ax.set_title(f"{title}\nmatching rate={matching_rate:.4f}")
    ax.set_xlabel("Predicted symbol")
    ax.set_ylabel("True symbol")
    ax.set_xticks(range(len(symbols)), list(symbols), fontsize=7)
    ax.set_yticks(range(len(symbols)), list(symbols), fontsize=7)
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

    def values(key: str) -> list[float]:
        result = []
        for row in rows:
            try:
                result.append(float(row[key]))
            except (KeyError, TypeError, ValueError):
                result.append(float("nan"))
        return result

    def has_finite(series: list[float]) -> bool:
        return bool(np.isfinite(np.asarray(series, dtype=float)).any())

    def has_signal(series: list[float], *, atol: float = 1e-12) -> bool:
        array = np.asarray(series, dtype=float)
        finite = array[np.isfinite(array)]
        return bool(finite.size and np.any(np.abs(finite) > atol))

    def same_finite_values(left: list[float], right: list[float]) -> bool:
        left_array = np.asarray(left, dtype=float)
        right_array = np.asarray(right, dtype=float)
        finite = np.isfinite(left_array) & np.isfinite(right_array)
        return bool(
            finite.any()
            and np.allclose(
                left_array[finite], right_array[finite], rtol=1e-9, atol=1e-12
            )
        )

    def plot_if_active(axis, key: str, label: str, **kwargs) -> bool:
        series = values(key)
        if not has_signal(series):
            return False
        axis.plot(steps, series, label=label, **kwargs)
        return True

    steps = [int(row["step"]) for row in rows]
    fig, axes_grid = plt.subplots(3, 3, figsize=(16, 12.5))
    axes = axes_grid.reshape(-1)

    combined = values("val_objective")
    prediction = values("val_pred_direction_objective")
    fine_tune_combined = values("val_combined_objective")
    axes[0].plot(steps, combined, label=("selection: V3 objective"
                                       if has_finite(fine_tune_combined) else "combined objective"))
    if has_finite(fine_tune_combined):
        axes[0].plot(steps, fine_tune_combined, label="V3 + arithmetic (diagnostic)", linestyle="--")
    if has_finite(prediction) and not same_finite_values(combined, prediction):
        axes[0].plot(steps, prediction, label="prediction direction")
    plot_if_active(axes[0], "val_ood_self_recon_loss", "OOD self recon")
    plot_if_active(
        axes[0],
        "val_predicted_image_recon_loss",
        "predicted-image recon",
    )
    plot_if_active(
        axes[0],
        "val_triplet_self_recon_loss",
        "triplet self recon",
    )
    axes[0].set_title("Label-free validation objective")
    axes[0].legend(fontsize=8)

    operation_series = values("val_operation_accuracy")
    if not has_finite(operation_series):
        operation_series = values("val_au_accuracy")
    all_series = values("val_all_accuracy")
    if not has_finite(all_series):
        all_series = values("val_az_accuracy")
    fixed_operation_series = values("val_fixed_operation_accuracy")
    if not has_finite(fixed_operation_series):
        fixed_operation_series = values("val_fixed_au_accuracy")
    axes[1].plot(steps, operation_series, label="operation-domain current map")
    if not same_finite_values(operation_series, all_series):
        axes[1].plot(steps, all_series, label="all-symbol current map")
    axes[1].plot(
        steps,
        fixed_operation_series,
        linestyle="--",
        label="operation-domain run-start map",
    )
    axes[1].set_title("OOD recognition")
    baseline_path = metrics_csv.parent / "baseline.json"
    baseline_accuracy = next((v for v in operation_series if math.isfinite(v)), 0.0)
    if baseline_path.exists():
        initial = json.loads(baseline_path.read_text()).get("ood_val", {})
        baseline_accuracy = initial.get(
            "operation_accuracy", initial.get("au_accuracy", baseline_accuracy)
        )
    lower, upper = recognition_limits(baseline_accuracy)
    axes[1].set_ylim(lower, upper)
    # Cropping must not silently hide a collapse below the requested range.
    below = np.asarray(operation_series) < lower
    if below.any():
        axes[1].scatter(np.asarray(steps)[below], np.full(below.sum(), lower),
                        marker="v", color="firebrick", clip_on=False, zorder=5)
        axes[1].text(.02, .02, f"{below.sum()} current-map points below axis",
                     transform=axes[1].transAxes, fontsize=8, color="firebrick")
    axes[1].legend(fontsize=8)

    source_recognition_plotted = False
    source_operation = values("source_val_operation_accuracy")
    if not has_finite(source_operation):
        source_operation = values("source_val_au_accuracy")
    source_all = values("source_val_all_accuracy")
    if not has_finite(source_all):
        source_all = values("source_val_az_accuracy")
    source_fixed = values("source_val_fixed_operation_accuracy")
    if not has_finite(source_fixed):
        source_fixed = values("source_val_fixed_au_accuracy")
    if has_finite(source_operation):
        axes[2].plot(steps, source_operation, label="source operation current map")
        source_recognition_plotted = True
    if has_finite(source_all) and not same_finite_values(source_operation, source_all):
        axes[2].plot(steps, source_all, label="source all-symbol current map")
        source_recognition_plotted = True
    if has_finite(source_fixed):
        axes[2].plot(
            steps,
            source_fixed,
            label="source operation run-start map",
            linestyle="--",
        )
        source_recognition_plotted = True
    if source_recognition_plotted:
        axes[2].set_title("Seen-source recognition reference")
        axes[2].set_ylim(0.0, 1.02)
        axes[2].legend(fontsize=8)
    else:
        axes[2].set_visible(False)

    axes[3].plot(
        steps,
        values("val_addition_number_accuracy"),
        label="number (current source map)",
    )
    axes[3].plot(
        steps,
        values("val_addition_fixed_number_accuracy"),
        linestyle="--",
        label="number (run-start map)",
    )
    axes[3].plot(
        steps,
        values("val_addition_exact_code_accuracy"),
        label="observed-target exact code",
        linestyle="-.",
    )
    lmca = values("val_label_majority_code_accuracy")
    if has_finite(lmca):
        axes[3].plot(
            steps,
            lmca,
            linewidth=2.0,
            label="LMCA (ideal encoder)",
            linestyle=":",
        )
    axes[3].set_title("OOD addition accuracy")
    axes[3].set_ylim(0.0, 1.02)
    axes[3].legend(fontsize=8)
    if not has_finite(values("val_addition_number_accuracy")):
        axes[3].clear()
        for index, (prefix, label) in enumerate((("val", "OOD"), ("source_val", "source"))):
            axes[3].plot(steps, values(f"{prefix}_active_codes"),
                         label=f"{label} active codes",
                         linestyle="-" if index == 0 else "--")
            axes[3].plot(steps, values(f"{prefix}_usage_perplexity"),
                         label=f"{label} usage perplexity",
                         linestyle="-." if index == 0 else ":")
        axes[3].set_title("Code usage")
        axes[3].legend(fontsize=8)

    auxiliary_plotted = plot_if_active(
        axes[4],
        "optim_target_direction_loss",
        "c-target direction (train)",
    )
    auxiliary_plotted |= plot_if_active(
        axes[4],
        "optim_weighted_ood_self_recon_loss",
        "OOD self recon (train)",
    )
    auxiliary_plotted |= plot_if_active(
        axes[4],
        "optim_weighted_predicted_image_recon_loss",
        "predicted-image recon (train)",
    )
    auxiliary_plotted |= plot_if_active(
        axes[4],
        "optim_weighted_triplet_self_recon_loss",
        "triplet self recon (train)",
    )
    auxiliary_plotted |= plot_if_active(
        axes[4],
        "optim_weighted_triplet_v3_structure_loss",
        "triplet V3 structure (train)",
    )
    schedule_axis = axes[4].twinx()
    schedule_plotted = plot_if_active(
        schedule_axis,
        "effective_target_grad_weight",
        "target-gradient weight",
        color="black",
        linestyle="--",
    )
    if schedule_plotted:
        schedule_axis.set_ylabel("Target-gradient weight")
    else:
        schedule_axis.set_yticks([])
    axes[4].set_title("Training auxiliary losses and schedule")
    lines, labels = axes[4].get_legend_handles_labels()
    schedule_lines, schedule_labels = schedule_axis.get_legend_handles_labels()
    if auxiliary_plotted or schedule_plotted:
        axes[4].legend(lines + schedule_lines, labels + schedule_labels, fontsize=7)
    elif has_finite(values("val_v3_recon_loss")):
        axes[4].plot(steps, values("val_v3_recon_loss"), label="OOD validation")
        axes[4].plot(steps, values("source_val_v3_recon_loss"),
                     label="source validation", linestyle="--")
        axes[4].set_title("Reconstruction MSE (validation)")
        axes[4].legend(fontsize=8)
    else:
        axes[4].set_visible(False)
        schedule_axis.set_visible(False)

    for key, label in (("val_code_purity", "OOD code purity"),
                       ("val_oracle_one_to_one_accuracy", "OOD Hungarian accuracy (fragments)")):
        if has_finite(values(key)):
            axes[5].plot(steps, values(key), label=label)
    axes[5].set_title("OOD semantic separability")
    axes[5].set_ylim(0.0, 1.02)
    axes[5].legend(fontsize=8)

    current_alignment = values(
        "val_local_majority_vs_current_source_agreement"
    )
    if has_finite(current_alignment):
        axes[6].plot(
            steps,
            current_alignment,
            label="OOD vs current source",
        )
    axes[6].plot(
        steps,
        values("val_local_majority_vs_fixed_source_agreement"),
        linestyle="--",
        label="OOD vs run-start source",
    )
    axes[6].set_title("Cross-domain majority semantics (codes)")
    axes[6].set_ylim(0.0, 1.02)
    axes[6].legend(fontsize=8)

    source_identity_series = [
        ("source_assignment_agreement", "exact assignment retention"),
        ("source_mapping_majority_agreement", "majority-map retention"),
    ]
    source_identity_plotted = False
    for key, label in source_identity_series:
        series = values(key)
        if not has_finite(series):
            continue
        axes[7].plot(steps, series, label=label)
        source_identity_plotted = True
    if source_identity_plotted:
        axes[7].set_title("Source atom-identity retention")
        axes[7].set_ylim(0.0, 1.02)
        axes[7].legend(fontsize=8)
    else:
        axes[7].set_visible(False)

    source_semantic_series = [
        ("source_val_code_purity", "Code purity"),
        ("source_val_oracle_one_to_one_accuracy", "Hungarian accuracy (fragments)"),
        ("mlccr_operation", "MLCCR operation domain"),
        ("mlccr_all", "MLCCR all symbols"),
    ]
    source_semantic_plotted = False
    for index, (key, label) in enumerate(source_semantic_series):
        series = values(key)
        if not has_finite(series):
            continue
        axes[8].plot(steps, series, label=label, linestyle=("-", "--", ":", "-.")[index % 4])
        source_semantic_plotted = True
    if source_semantic_plotted:
        axes[8].set_title("Source semantic health")
        axes[8].set_ylim(0.0, 1.02)
        axes[8].legend(fontsize=8)
    else:
        axes[8].set_visible(False)
    for axis in axes:
        if not axis.get_visible():
            continue
        axis.set_xlabel("Step")
        axis.grid(alpha=0.25)
    fig.tight_layout()
    fig.savefig(output_path, dpi=180)
    plt.close(fig)


def _flatten_content(prefix: str, payload: dict) -> dict:
    return {
        f"{prefix}_operation_accuracy": payload["operation_accuracy"],
        f"{prefix}_all_accuracy": payload["all_accuracy"],
        f"{prefix}_fixed_operation_accuracy": payload[
            "fixed_operation_accuracy"
        ],
        f"{prefix}_fixed_all_accuracy": payload["fixed_all_accuracy"],
        f"{prefix}_au_accuracy": payload["au_accuracy"],
        f"{prefix}_az_accuracy": payload["az_accuracy"],
        f"{prefix}_fixed_au_accuracy": payload["fixed_au_accuracy"],
        f"{prefix}_fixed_az_accuracy": payload["fixed_az_accuracy"],
        f"{prefix}_active_codes": payload["active_codes"],
        f"{prefix}_usage_perplexity": payload["usage_perplexity"],
        f"{prefix}_oracle_one_to_one_accuracy": payload["oracle_one_to_one_accuracy"],
        f"{prefix}_code_purity": payload.get("code_purity"),
        f"{prefix}_local_majority_vs_current_source_agreement": payload[
            "local_majority_vs_current_source_agreement"
        ],
        f"{prefix}_local_majority_vs_fixed_source_agreement": payload[
            "local_majority_vs_fixed_source_agreement"
        ],
    }


def _compact_content_evaluation(payload: dict) -> dict:
    omitted = {
        "code_counts",
        "confusion",
        "fixed_confusion",
        "page_records",
        "code_majority_mapping",
        "label_majority_mapping",
    }
    return {key: value for key, value in payload.items() if key not in omitted}


def estimate_adaptation_source_mapping(v3: FrozenV3, config: dict) -> dict:
    """Estimate the source code majority mapping for the current V3 state."""
    return estimate_codebook_mapping(
        v3,
        resolve_path(config["source_mapping_dir"]),
        batch_size=int(config.get("mapping_batch_size", 128)),
        fragment_len=int(config["fragment_len"]),
        max_pages=int(config["mapping_max_pages"]),
        content_symbols=config.get("content_symbols"),
    )


def mapping_to_int_labels(mapping: dict) -> dict[int, int]:
    return {
        int(code): int(label)
        for code, label in mapping["code_to_label"].items()
    }


def _mlccr_fields(
    metrics: dict,
    operation_label_count: int,
    all_label_count: int,
) -> dict:
    result = {
        key: value for key, value in metrics.items() if key.startswith("mlccr_")
    }
    operation_prefix = f"mlccr_{operation_label_count}"
    all_prefix = f"mlccr_{all_label_count}"
    result["mlccr_operation"] = metrics[operation_prefix]
    result["mlccr_all"] = metrics[all_prefix]
    for suffix in (
        "healthy_label_count",
        "label_count",
        "missing_majority_code_count",
        "roundtrip_mismatch_count",
    ):
        result[f"mlccr_operation_{suffix}"] = metrics[
            f"{operation_prefix}_{suffix}"
        ]
        result[f"mlccr_all_{suffix}"] = metrics[f"{all_prefix}_{suffix}"]
    return result


def adapt(config: dict) -> Path:
    config = dict(config)
    config.setdefault("adaptation_prediction_loss", "embedding_distance")
    config.setdefault("target_vq_ce_loss_weight", 0.0)
    config.setdefault("pred_commit_loss_weight", 0.0)
    config.setdefault("ood_self_recon_loss_weight", 0.0)
    config.setdefault("predicted_image_recon_loss_weight", 0.0)
    config.setdefault("triplet_self_recon_loss_weight", 0.0)
    config.setdefault("triplet_v3_structure_loss_weight", 0.0)
    config.setdefault("adaptation_visual_enabled", True)
    config.setdefault("adaptation_visual_interval", 2000)
    config.setdefault("adaptation_visual_num_addition_examples", 8)
    config.setdefault("adaptation_visual_max_styles", 8)
    config.setdefault("adaptation_visual_sample_seed", 20260924)
    content_symbols = normalize_content_symbols(config.get("content_symbols"))
    number_min = int(config.get("number_min", 0))
    number_max = int(config.get("number_max", 20))
    if number_min != 0 or not 0 <= number_max < len(content_symbols):
        raise ValueError("Adaptation requires number_min=0 and number_max within content_symbols.")
    operation_label_count = number_max + 1
    all_label_count = len(content_symbols)
    n_fragments = int(config.get("v3_n_fragments", all_label_count))
    if n_fragments != all_label_count:
        raise ValueError("Adaptation page batches must contain every configured content symbol.")
    config["content_symbols"] = content_symbols
    config["number_min"] = number_min
    config["number_max"] = number_max
    config["v3_n_fragments"] = n_fragments
    for key in (
        "ood_self_recon_loss_weight",
        "predicted_image_recon_loss_weight",
        "triplet_self_recon_loss_weight",
        "triplet_v3_structure_loss_weight",
        "pred_commit_loss_weight",
    ):
        if float(config[key]) < 0.0:
            raise ValueError(f"{key} must be non-negative.")
    if int(config["adaptation_visual_interval"]) < 0:
        raise ValueError("adaptation_visual_interval must be non-negative.")
    if int(config["adaptation_visual_num_addition_examples"]) <= 0:
        raise ValueError("adaptation_visual_num_addition_examples must be positive.")
    if int(config["adaptation_visual_max_styles"]) <= 0:
        raise ValueError("adaptation_visual_max_styles must be positive.")
    setup_seed(int(config["seed"]))
    device = choose_device(str(config.get("device", "cuda")))
    mode = str(config["adaptation_mode"])
    prediction_loss_mode = str(config["adaptation_prediction_loss"])
    if mode not in ADAPTATION_MODES:
        raise ValueError(f"adaptation_mode must be one of {sorted(ADAPTATION_MODES)}")
    if prediction_loss_mode not in ADAPTATION_PREDICTION_LOSSES:
        raise ValueError(
            "adaptation_prediction_loss must be one of "
            f"{sorted(ADAPTATION_PREDICTION_LOSSES)}"
        )
    target_vq_ce_weight = float(config["target_vq_ce_loss_weight"])
    pred_commit_weight = float(config["pred_commit_loss_weight"])
    if pred_commit_weight > 0 and (
        mode not in {"pred_only", "bifoa"} or prediction_loss_mode != "embedding_distance"
    ):
        raise ValueError("Prediction commitment requires pred_only/bifoa embedding_distance.")
    if target_vq_ce_weight < 0.0:
        raise ValueError("target_vq_ce_loss_weight must be non-negative.")
    if prediction_loss_mode == "target_vq_ce":
        if mode != "pred_only":
            raise ValueError("target_vq_ce currently requires adaptation_mode: pred_only.")
        if target_vq_ce_weight <= 0.0:
            raise ValueError("target_vq_ce requires target_vq_ce_loss_weight > 0.")
        if any(
            float(config.get(key, 0.0)) != 0.0
            for key in ("plus_loss_weight", "plus_l1_loss_weight", "target_grad_weight")
        ):
            raise ValueError(
                "target_vq_ce replaces embedding MSE/L1 and requires "
                "plus_loss_weight, plus_l1_loss_weight, and target_grad_weight to be zero."
            )
    elif target_vq_ce_weight != 0.0:
        raise ValueError(
            "target_vq_ce_loss_weight must be zero with embedding_distance."
        )
    if mode == "pred_only" and float(config.get("target_grad_weight", 0.0)) != 0.0:
        raise ValueError("pred_only requires target_grad_weight: 0.0")
    if mode == "bifoa" and float(config.get("target_grad_weight", 0.0)) <= 0.0:
        raise ValueError("bifoa requires target_grad_weight > 0")
    if mode == "triplet_recon_only":
        if float(config["triplet_self_recon_loss_weight"]) <= 0.0:
            raise ValueError(
                "triplet_recon_only requires triplet_self_recon_loss_weight > 0."
            )
        if any(
            float(config.get(key, 0.0)) != 0.0
            for key in (
                "plus_loss_weight",
                "plus_l1_loss_weight",
                "target_grad_weight",
                "target_vq_ce_loss_weight",
                "ood_self_recon_loss_weight",
                "predicted_image_recon_loss_weight",
            )
        ):
            raise ValueError(
                "triplet_recon_only requires all arithmetic and other OOD "
                "reconstruction weights to be zero."
            )
    if (
        float(config["triplet_self_recon_loss_weight"]) > 0.0
        and mode not in {"triplet_recon_only", "pred_only", "bifoa"}
    ):
        raise ValueError(
            "triplet_self_recon_loss_weight > 0 requires triplet_recon_only, "
            "pred_only, or bifoa."
        )
    if (
        float(config["triplet_v3_structure_loss_weight"]) > 0.0
        and mode not in {"pred_only", "bifoa"}
    ):
        raise ValueError(
            "triplet_v3_structure_loss_weight > 0 requires pred_only or bifoa."
        )
    source_replay_enabled = bool(config.get("source_replay_enabled", False))
    # Held-out retention diagnostics must survive removal of the source optimizer stream.
    source_eval_enabled = bool(config.get("source_replay_val_dir"))
    adaptation_scope = str(config.get("v3_adaptation_scope", "content_path"))
    train_plus = bool(config.get("train_plus_during_adaptation", False))
    if mode == "triplet_recon_only" and train_plus:
        raise ValueError("triplet_recon_only requires a frozen plus-net.")
    if adaptation_scope not in V3_ADAPTATION_SCOPES:
        raise ValueError(
            f"v3_adaptation_scope must be one of {sorted(V3_ADAPTATION_SCOPES)}"
        )
    if source_replay_enabled and not config.get("source_replay_train_dir"):
        raise ValueError("source_replay_enabled=true requires source_replay_train_dir.")
    if source_replay_enabled and not config.get("source_replay_val_dir"):
        raise ValueError("source_replay_enabled=true requires source_replay_val_dir.")
    if mode == "zero_shot" and (source_replay_enabled or train_plus):
        raise ValueError("zero_shot cannot enable source replay or train the plus-net.")
    resume_checkpoint_path = config.get("resume_checkpoint")
    if resume_checkpoint_path and mode == "zero_shot":
        raise ValueError("zero_shot cannot resume an adaptation optimizer state.")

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
    if pred_commit_weight > 0 and addition_model.prediction_mode != "content":
        raise ValueError("Prediction commitment requires a content/codeRecon teacher.")
    if (
        prediction_loss_mode == "target_vq_ce"
        and addition_model.prediction_mode != "code_logits"
    ):
        raise ValueError(
            "target_vq_ce requires a teacher with prediction_mode: code_logits."
        )
    if bool(config.get("enforce_teacher_gate", True)) and mode != "zero_shot":
        teacher_number_accuracy = teacher_metadata["eval_number_accuracy"]
        teacher_code_accuracy = teacher_metadata["eval_code_accuracy"]
        if teacher_number_accuracy is None or teacher_code_accuracy is None:
            raise RuntimeError("Teacher checkpoint does not contain evaluation accuracy metrics.")
        teacher_number_min = float(config.get("teacher_number_accuracy_min", 0.60))
        teacher_code_min = float(config.get("teacher_code_accuracy_min", 0.50))
        if float(teacher_number_accuracy) < teacher_number_min or float(teacher_code_accuracy) < teacher_code_min:
            raise RuntimeError(
                "Teacher gate failed: "
                f"number_accuracy={float(teacher_number_accuracy):.4f} < {teacher_number_min:.4f} or "
                f"code_accuracy={float(teacher_code_accuracy):.4f} < {teacher_code_min:.4f}."
            )
    config.update(
        {
            "resolved_run_dir": str(run_dir),
            "resolved_v3_config": str(v3_config_path),
            "resolved_v3_checkpoint": str(v3_checkpoint_path),
            "resolved_v3_checkpoint_sha256": sha256_file(v3_checkpoint_path),
            "resolved_teacher": teacher_metadata,
            "resolved_resume_checkpoint": (
                str(resolve_path(resume_checkpoint_path))
                if resume_checkpoint_path
                else None
            ),
        }
    )
    dump_yaml(config, run_dir / "config.yaml")
    write_pipeline_snapshot(config, run_dir, "adapt")

    fixed_source_mapping = estimate_adaptation_source_mapping(v3, config)
    save_json(fixed_source_mapping, run_dir / "source_code_to_letter_mapping.json")
    save_json(
        fixed_source_mapping,
        run_dir / "source_code_to_letter_mapping_initial.json",
    )
    fixed_source_code_to_label = mapping_to_int_labels(fixed_source_mapping)
    fixed_source_label_to_code = label_majority_codes_from_mapping(
        fixed_source_mapping
    )
    current_source_mapping = fixed_source_mapping
    current_source_code_to_label = dict(fixed_source_code_to_label)
    current_source_label_to_code = dict(fixed_source_label_to_code)

    triplets = torch.tensor(
        enumerate_int_triplets(number_min, number_max), dtype=torch.long, device=device
    )
    val_loader = make_limited_page_loader(
        config["ood_val_dir"],
        batch_size=int(config["eval_page_batch_size"]),
        fragment_len=int(config["fragment_len"]),
        n_fragments=n_fragments,
        content_symbols=content_symbols,
        max_pages=int(config.get("val_max_pages", 0)),
    )

    recognition_kwargs = {
        "fixed_code_to_label": fixed_source_code_to_label,
        "batch_size": int(config["eval_batch_size"]),
        "fragment_len": int(config["fragment_len"]),
        "content_symbols": content_symbols,
        "operation_label_count": operation_label_count,
    }
    v3_loss_fn = (
        build_v3_loss(v3, include_rank=False)
        if float(config["triplet_v3_structure_loss_weight"]) > 0.0
        else None
    )
    baseline_ood_val = evaluate_content_recognition(
        v3,
        config["ood_val_dir"],
        current_code_to_label=current_source_code_to_label,
        max_pages=int(config.get("val_max_pages", 0)),
        **recognition_kwargs,
    )
    baseline_ood_test = evaluate_content_recognition(
        v3,
        config["ood_test_dir"],
        current_code_to_label=current_source_code_to_label,
        max_pages=int(config.get("ood_test_max_pages", 0)),
        **recognition_kwargs,
    )
    baseline_seen_test = evaluate_content_recognition(
        v3,
        config["seen_test_dir"],
        current_code_to_label=current_source_code_to_label,
        max_pages=int(config.get("seen_test_max_pages", 0)),
        **recognition_kwargs,
    )
    baseline = {
        "ood_val": baseline_ood_val,
        "ood_test": baseline_ood_test,
        "seen_test": baseline_seen_test,
    }
    baseline["ood_val_objective"] = evaluate_adaptation_objective(
        v3,
        addition_model,
        val_loader,
        triplets,
        mode=mode,
        triplets_per_page=int(config["addition_triplets_per_page"]),
        mse_weight=float(config["plus_loss_weight"]),
        l1_weight=float(config["plus_l1_loss_weight"]),
        prediction_loss_mode=prediction_loss_mode,
        target_vq_ce_weight=target_vq_ce_weight,
        pred_commit_weight=pred_commit_weight,
        current_code_to_label=current_source_code_to_label,
        label_to_majority_code=current_source_label_to_code,
        fixed_code_to_label=fixed_source_code_to_label,
        ood_self_recon_weight=float(config["ood_self_recon_loss_weight"]),
        predicted_image_recon_weight=float(
            config["predicted_image_recon_loss_weight"]
        ),
        triplet_self_recon_weight=float(
            config["triplet_self_recon_loss_weight"]
        ),
        triplet_v3_structure_weight=float(
            config["triplet_v3_structure_loss_weight"]
        ),
        v3_loss_fn=v3_loss_fn,
    )
    if source_eval_enabled:
        baseline["source_val"] = evaluate_content_recognition(
            v3,
            config["source_replay_val_dir"],
            current_code_to_label=current_source_code_to_label,
            max_pages=int(config.get("source_replay_val_max_pages", 0)),
            **recognition_kwargs,
        )
    save_json(baseline, run_dir / "baseline.json")
    write_confusion(
        run_dir / "vis" / "ood_confusion_baseline.png",
        baseline_ood_test["confusion"],
        "AGUSA OOD baseline (current mapping)",
        content_symbols=content_symbols,
    )
    write_confusion(
        run_dir / "vis" / "ood_confusion_baseline_fixed.png",
        baseline_ood_test["fixed_confusion"],
        "AGUSA OOD baseline (fixed mapping)",
        content_symbols=content_symbols,
    )
    if bool(config["adaptation_visual_enabled"]):
        write_adaptation_visual_bundle(
            v3=v3,
            addition_model=addition_model,
            config=config,
            run_dir=run_dir,
            tag=adaptation_visual_tag(kind="baseline"),
            state_label="baseline (before adaptation)",
            current_source_mapping=current_source_mapping,
            recognition=baseline_ood_val,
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

    initial_encoder = _parameter_snapshot(v3.model.encoder)
    initial_decoder = _parameter_snapshot(v3.model.decoder)
    initial_codebook = v3.model.vq.codebook.detach().cpu().clone()
    initial_plus = _state_snapshot(addition_model)
    initial_plus_params = _parameter_snapshot(addition_model)
    v3_params, plus_params = configure_v3_adaptation(
        v3,
        addition_model,
        scope=adaptation_scope,
        train_plus=train_plus,
        freeze_vq_parameters=(
            not bool(config.get("source_update_codebook", True))
            and not bool(config.get("ood_update_codebook", False))
        ),
    )
    optimizer_groups = build_adaptation_optimizer_groups(
        v3, v3_params, plus_params, config
    )
    optimizer = torch.optim.AdamW(optimizer_groups)
    train_loader = make_v3_page_loader(
        resolve_path(config["ood_adapt_dir"]),
        batch_size=int(config["batch_size"]),
        fragment_len=int(config["fragment_len"]),
        n_fragments=n_fragments,
        content_symbols=content_symbols,
        deterministic=False,
        sample_seed=int(config["seed"]),
        shuffle=True,
        num_workers=int(config["num_workers"]),
        pin_memory=bool(config.get("pin_memory", False)),
        prefetch_factor=config.get("dataloader_prefetch_factor"),
    )
    train_iter = iter_batches_forever(train_loader)
    source_train_iter = None
    source_val_loader = None
    source_reference_indices = None
    if source_replay_enabled:
        source_train_loader = make_v3_page_loader(
            resolve_path(config["source_replay_train_dir"]),
            batch_size=int(config.get("source_replay_batch_size", config["batch_size"])),
            fragment_len=int(config["fragment_len"]),
            n_fragments=n_fragments,
            content_symbols=content_symbols,
            deterministic=False,
            sample_seed=int(config["seed"]) + 100003,
            shuffle=True,
            num_workers=int(config["num_workers"]),
            pin_memory=bool(config.get("pin_memory", False)),
            prefetch_factor=config.get("dataloader_prefetch_factor"),
        )
        source_train_iter = iter_batches_forever(source_train_loader)
    if source_eval_enabled:
        source_val_loader = make_limited_page_loader(
            config["source_replay_val_dir"],
            batch_size=int(config.get("source_replay_eval_batch_size", config["eval_page_batch_size"])),
            fragment_len=int(config["fragment_len"]),
            n_fragments=n_fragments,
            content_symbols=content_symbols,
            max_pages=int(config.get("source_replay_val_max_pages", 0)),
        )
        source_v3_loss_fn = build_v3_loss(v3)
        source_reference_indices = collect_page_code_indices(v3, source_val_loader)
        baseline["source_val_v3_loss"] = evaluate_v3_page_loss(
            v3, source_v3_loss_fn, source_val_loader
        )
        baseline["source_assignment_agreement"] = 1.0
        save_json(baseline, run_dir / "baseline.json")
    start_step = 0
    if resume_checkpoint_path:
        resume_state = load_adaptation_resume(
            resume_checkpoint_path,
            v3=v3,
            addition_model=addition_model,
            optimizer=optimizer,
            resume_optimizer=bool(config.get("resume_optimizer", True)),
        )
        start_step = int(resume_state.get("step", 0))
        if start_step <= 0:
            raise ValueError("Resume checkpoint must contain a positive training step.")
        checkpoint_run_name = str(resume_state.get("config", {}).get("run_name", ""))
        if checkpoint_run_name and checkpoint_run_name != str(config["run_name"]):
            raise ValueError(
                "Resume checkpoint run_name does not match the requested run: "
                f"{checkpoint_run_name!r} != {config['run_name']!r}"
            )
        config["resume_start_step"] = start_step
        dump_yaml(config, run_dir / "config.yaml")
        print(
            f"Resumed adaptation from {resolve_path(resume_checkpoint_path)} "
            f"at step {start_step}."
        )
    metrics_csv = run_dir / "metrics.csv"
    metrics_jsonl = run_dir / "metrics.jsonl"
    best_value = float("inf")
    best_checkpoint_path = run_dir / "best_1.pt"
    if resume_checkpoint_path and best_checkpoint_path.exists():
        best_state = torch.load(best_checkpoint_path, map_location="cpu")
        best_value = float(best_state.get("val_objective", float("inf")))
    max_steps = int(config["max_steps"])
    if max_steps <= start_step:
        raise ValueError(
            f"max_steps={max_steps} must be greater than resume step {start_step}."
        )
    eval_interval = int(config["eval_interval"])

    for step in range(start_step + 1, max_steps + 1):
        optimizer.zero_grad(set_to_none=True)
        source_losses = None
        source_grad_norm = 0.0
        weighted_source_loss_value = 0.0
        if source_replay_enabled:
            set_source_replay_train_mode(v3, addition_model, train_plus=train_plus)
            source_batch = next(source_train_iter)
            source_images = source_batch["images"].to(device, non_blocking=True)
            source_forward = forward_v3_page(
                v3,
                source_images,
                source_v3_loss_fn,
                freeze_codebook=not bool(config.get("source_update_codebook", True)),
            )
            source_losses = source_forward.losses
            weighted_source_loss = (
                float(config.get("source_v3_loss_weight", 1.0))
                * source_losses["total_loss"]
            )
            weighted_source_loss.backward()
            weighted_source_loss_value = float(weighted_source_loss.detach().item())
            source_grad_norm = grad_global_norm(v3_params)

        ood_batch_config = AdaptationBatchConfig.from_config(config, step)
        set_ood_adaptation_mode(
            v3,
            addition_model,
            train_plus=train_plus,
            update_codebook=ood_batch_config.update_codebook,
        )
        ood_step = forward_adaptation_batch(
            v3=v3,
            addition_model=addition_model,
            batch=next(train_iter),
            triplets=triplets,
            config=ood_batch_config,
            step=step,
            device=device,
            v3_loss_fn=v3_loss_fn,
        )
        loss = ood_step.total

        loss.backward()
        encoder_grad_norm = grad_global_norm(
            param for param in v3.model.encoder.parameters() if param.requires_grad
        )
        decoder_grad_norm = grad_global_norm(
            param for param in v3.model.decoder.parameters() if param.requires_grad
        )
        combined_v3_grad_norm = grad_global_norm(v3_params)
        plus_grad_norm = grad_global_norm(addition_model.parameters())
        optimizer.step()
        ood_metric_values = ood_step.metric_values()
        weighted_arithmetic_loss_value = ood_metric_values[
            "optim_weighted_arithmetic_loss"
        ]
        weighted_self_recon_value = ood_metric_values[
            "optim_weighted_ood_self_recon_loss"
        ]
        weighted_predimg_recon_value = ood_metric_values[
            "optim_weighted_predicted_image_recon_loss"
        ]
        weighted_triplet_recon_value = ood_metric_values[
            "optim_weighted_triplet_self_recon_loss"
        ]
        weighted_triplet_structure_value = ood_metric_values[
            "optim_weighted_triplet_v3_structure_loss"
        ]
        effective_target_weight = ood_step.effective_target_grad_weight
        total_loss_value = weighted_source_loss_value + float(loss.detach().item())

        if step == 1 or step % eval_interval == 0 or step == max_steps:
            v3.model.eval()
            addition_model.eval()
            current_source_mapping = estimate_adaptation_source_mapping(v3, config)
            current_source_code_to_label.clear()
            current_source_code_to_label.update(
                mapping_to_int_labels(current_source_mapping)
            )
            current_source_label_to_code.clear()
            current_source_label_to_code.update(
                label_majority_codes_from_mapping(current_source_mapping)
            )
            save_json(
                current_source_mapping,
                run_dir / "source_code_to_letter_mapping_current.json",
            )
            save_json(
                current_source_mapping,
                run_dir / f"source_code_to_letter_mapping_step_{step}.json",
            )
            source_mapping_agreement = compare_code_majority_mappings(
                fixed_source_code_to_label,
                current_source_code_to_label,
            )
            source_mapping_agreement_au = compare_code_majority_mappings(
                fixed_source_code_to_label,
                current_source_code_to_label,
                label_max=number_max,
            )
            val_objective_metrics = evaluate_adaptation_objective(
                v3,
                addition_model,
                val_loader,
                triplets,
                mode=mode,
                triplets_per_page=int(config["addition_triplets_per_page"]),
                mse_weight=float(config["plus_loss_weight"]),
                l1_weight=float(config["plus_l1_loss_weight"]),
                prediction_loss_mode=prediction_loss_mode,
                target_vq_ce_weight=target_vq_ce_weight,
                pred_commit_weight=pred_commit_weight,
                current_code_to_label=current_source_code_to_label,
                label_to_majority_code=current_source_label_to_code,
                fixed_code_to_label=fixed_source_code_to_label,
                ood_self_recon_weight=float(config["ood_self_recon_loss_weight"]),
                predicted_image_recon_weight=float(
                    config["predicted_image_recon_loss_weight"]
                ),
                triplet_self_recon_weight=float(
                    config["triplet_self_recon_loss_weight"]
                ),
                triplet_v3_structure_weight=float(
                    config["triplet_v3_structure_loss_weight"]
                ),
                v3_loss_fn=v3_loss_fn,
            )
            val_objective = float(val_objective_metrics["total_objective"])
            val_recognition = evaluate_content_recognition(
                v3,
                config["ood_val_dir"],
                current_code_to_label=current_source_code_to_label,
                max_pages=int(config.get("val_max_pages", 0)),
                **recognition_kwargs,
            )
            if bool(config["adaptation_visual_enabled"]) and should_write_periodic_visual(
                step,
                interval=int(config["adaptation_visual_interval"]),
                max_steps=max_steps,
            ):
                write_adaptation_visual_bundle(
                    v3=v3,
                    addition_model=addition_model,
                    config=config,
                    run_dir=run_dir,
                    tag=adaptation_visual_tag(kind="periodic", step=step),
                    state_label=f"adaptation step {step}",
                    current_source_mapping=current_source_mapping,
                    recognition=val_recognition,
                )
            encoder_drift = _parameter_drift_stats(v3.model.encoder, initial_encoder)
            decoder_drift = _parameter_drift_stats(v3.model.decoder, initial_decoder)
            codebook_drift = _tensor_drift_stats(v3.model.vq.codebook, initial_codebook)
            plus_drift_stats = _parameter_drift_stats(addition_model, initial_plus_params)
            plus_drift = _max_state_drift(addition_model, initial_plus)
            optimizer_lrs = {group["name"]: group["lr"] for group in optimizer.param_groups}
            row = {
                "step": step,
                "optim_encoder_lr": optimizer_lrs.get("v3"),
                "optim_decoder_lr": (
                    optimizer_lrs.get("decoder", optimizer_lrs.get("v3"))
                    if any(p.requires_grad for p in v3.model.decoder.parameters()) else None
                ),
                "optim_loss": total_loss_value,
                "optim_weighted_source_v3_loss": weighted_source_loss_value,
                **ood_metric_values,
                "source_grad_norm": source_grad_norm,
                "encoder_grad_norm": encoder_grad_norm,
                "decoder_grad_norm": decoder_grad_norm,
                "combined_v3_grad_norm": combined_v3_grad_norm,
                "plus_grad_norm": plus_grad_norm,
                "encoder_max_abs_drift": encoder_drift["max_abs"],
                "encoder_rms_from_init": encoder_drift["rms"],
                "encoder_relative_l2_from_init": encoder_drift["relative_l2"],
                "decoder_max_abs_drift": decoder_drift["max_abs"],
                "decoder_rms_from_init": decoder_drift["rms"],
                "decoder_relative_l2_from_init": decoder_drift["relative_l2"],
                "codebook_max_abs_drift": codebook_drift["max_abs"],
                "codebook_rms_from_init": codebook_drift["rms"],
                "codebook_relative_l2_from_init": codebook_drift["relative_l2"],
                "codebook_mean_l2_from_init": codebook_drift["mean_item_l2"],
                "codebook_max_l2_from_init": codebook_drift["max_item_l2"],
                "plus_max_abs_drift": plus_drift,
                "plus_rms_from_init": plus_drift_stats["rms"],
                "plus_relative_l2_from_init": plus_drift_stats["relative_l2"],
                "val_objective": val_objective,
                "val_pred_direction_objective": val_objective_metrics[
                    "pred_direction_objective"
                ],
                "val_target_vq_ce_loss": val_objective_metrics[
                    "target_vq_ce_loss"
                ],
                "val_pred_commit_loss": val_objective_metrics["pred_commit_loss"],
                "val_weighted_pred_commit_loss": val_objective_metrics["weighted_pred_commit_loss"],
                "val_ood_self_recon_loss": val_objective_metrics[
                    "ood_self_recon_loss"
                ],
                "val_predicted_image_recon_loss": val_objective_metrics[
                    "predicted_image_recon_loss"
                ],
                "val_triplet_self_recon_loss": val_objective_metrics[
                    "triplet_self_recon_loss"
                ],
                "val_triplet_v3_structure_loss": val_objective_metrics[
                    "triplet_v3_structure_loss"
                ],
                "val_triplet_v3_content_loss": val_objective_metrics[
                    "triplet_v3_content_loss"
                ],
                "val_triplet_v3_style_loss": val_objective_metrics[
                    "triplet_v3_style_loss"
                ],
                "val_triplet_v3_sample_loss": val_objective_metrics[
                    "triplet_v3_sample_loss"
                ],
                "val_triplet_v3_fragment_loss": val_objective_metrics[
                    "triplet_v3_fragment_loss"
                ],
                "val_addition_number_accuracy": val_objective_metrics[
                    "addition_number_accuracy"
                ],
                "val_addition_fixed_number_accuracy": val_objective_metrics[
                    "addition_fixed_number_accuracy"
                ],
                "val_addition_exact_code_accuracy": val_objective_metrics[
                    "addition_exact_code_accuracy"
                ],
                "val_label_majority_code_accuracy": val_objective_metrics[
                    "label_majority_code_accuracy"
                ],
                "val_label_majority_code_correct_count": val_objective_metrics[
                    "label_majority_code_correct_count"
                ],
                "val_label_majority_code_count": val_objective_metrics[
                    "label_majority_code_count"
                ],
                "val_label_majority_code_mapped_count": val_objective_metrics[
                    "label_majority_code_mapped_count"
                ],
                "val_label_majority_code_missing_mapping_count": (
                    val_objective_metrics[
                        "label_majority_code_missing_mapping_count"
                    ]
                ),
                **_mlccr_fields(
                    val_objective_metrics,
                    operation_label_count,
                    all_label_count,
                ),
                "val_addition_count": val_objective_metrics["addition_count"],
                "val_addition_unique_pair_count": val_objective_metrics[
                    "addition_unique_pair_count"
                ],
                "source_mapping_majority_agreement": source_mapping_agreement[
                    "agreement"
                ],
                "source_mapping_matching_code_count": source_mapping_agreement[
                    "matching_code_count"
                ],
                "source_mapping_compared_code_count": source_mapping_agreement[
                    "compared_code_count"
                ],
                "source_mapping_majority_agreement_au": source_mapping_agreement_au[
                    "agreement"
                ],
                **_flatten_content("val", val_recognition),
            }
            if source_eval_enabled:
                source_val_losses = evaluate_v3_page_loss(
                    v3, source_v3_loss_fn, source_val_loader
                )
                source_val_recognition = evaluate_content_recognition(
                    v3,
                    config["source_replay_val_dir"],
                    current_code_to_label=current_source_code_to_label,
                    max_pages=int(config.get("source_replay_val_max_pages", 0)),
                    **recognition_kwargs,
                )
                source_current_indices = collect_page_code_indices(v3, source_val_loader)
                row.update(flatten_v3_losses("optim_source", source_losses))
                row.update(
                    {
                        f"source_val_{key}": value
                        for key, value in source_val_losses.items()
                    }
                )
                row.update(_flatten_content("source_val", source_val_recognition))
                row["source_assignment_agreement"] = assignment_agreement(
                    source_reference_indices, source_current_indices
                )
            append_metrics(metrics_csv, metrics_jsonl, row)
            state = _move_to_cpu({
                "step": step,
                "v3_model": v3.model.state_dict(),
                "addition_model": addition_model.state_dict(),
                "optimizer": optimizer.state_dict(),
                "config": config,
                "val_objective": val_objective,
                "teacher": teacher_metadata,
                "resumed_from": config.get("resolved_resume_checkpoint"),
            })
            torch.save(state, run_dir / "latest.pt")
            if val_objective < best_value:
                best_value = val_objective
                torch.save(state, run_dir / "best_1.pt")
            write_adaptation_curves(metrics_csv, run_dir / "vis" / "adaptation_curves.png")
            plot_loss_curves(metrics_csv, run_dir / "vis" / "loss_curves.png")
            print(
                f"step={step} mode={mode} loss={total_loss_value:.6f} "
                f"source={weighted_source_loss_value:.6f} "
                f"arithmetic={weighted_arithmetic_loss_value:.6f} "
                f"target_vq_ce={ood_metric_values['optim_target_vq_ce_loss']:.6f} "
                f"self_recon={weighted_self_recon_value:.6f} "
                f"predimg_recon={weighted_predimg_recon_value:.6f} "
                f"triplet_recon={weighted_triplet_recon_value:.6f} "
                f"triplet_v3_structure={weighted_triplet_structure_value:.6f} "
                f"val_objective={val_objective:.6f} "
                f"val_au_acc={val_recognition['au_accuracy']:.4f} "
                f"val_add_num={float(val_objective_metrics['addition_number_accuracy']):.4f} "
                f"lmca={float(val_objective_metrics['label_majority_code_accuracy']):.4f} "
                f"mlccr_operation={float(val_objective_metrics[f'mlccr_{operation_label_count}']):.4f} "
                f"mlccr_all={float(val_objective_metrics[f'mlccr_{all_label_count}']):.4f} "
                f"target_w={effective_target_weight:.4f} "
                f"encoder_grad={encoder_grad_norm:.4f} "
                f"plus_drift={plus_drift:.3g} "
                f"codebook_drift={codebook_drift['mean_item_l2']:.3g}"
            )

    current_source_mapping = estimate_adaptation_source_mapping(v3, config)
    current_source_code_to_label.clear()
    current_source_code_to_label.update(mapping_to_int_labels(current_source_mapping))
    current_source_label_to_code.clear()
    current_source_label_to_code.update(
        label_majority_codes_from_mapping(current_source_mapping)
    )
    save_json(
        current_source_mapping,
        run_dir / "source_code_to_letter_mapping_current.json",
    )
    final_source_mapping_agreement = compare_code_majority_mappings(
        fixed_source_code_to_label, current_source_code_to_label
    )
    final_ood_test = evaluate_content_recognition(
        v3,
        config["ood_test_dir"],
        current_code_to_label=current_source_code_to_label,
        max_pages=int(config.get("ood_test_max_pages", 0)),
        **recognition_kwargs,
    )
    final_seen_test = evaluate_content_recognition(
        v3,
        config["seen_test_dir"],
        current_code_to_label=current_source_code_to_label,
        max_pages=int(config.get("seen_test_max_pages", 0)),
        **recognition_kwargs,
    )
    final_ood_val_objective = evaluate_adaptation_objective(
        v3,
        addition_model,
        val_loader,
        triplets,
        mode=mode,
        triplets_per_page=int(config["addition_triplets_per_page"]),
        mse_weight=float(config["plus_loss_weight"]),
        l1_weight=float(config["plus_l1_loss_weight"]),
        prediction_loss_mode=prediction_loss_mode,
        target_vq_ce_weight=target_vq_ce_weight,
        pred_commit_weight=pred_commit_weight,
        current_code_to_label=current_source_code_to_label,
        label_to_majority_code=current_source_label_to_code,
        fixed_code_to_label=fixed_source_code_to_label,
        ood_self_recon_weight=float(config["ood_self_recon_loss_weight"]),
        predicted_image_recon_weight=float(
            config["predicted_image_recon_loss_weight"]
        ),
        triplet_self_recon_weight=float(
            config["triplet_self_recon_loss_weight"]
        ),
        triplet_v3_structure_weight=float(
            config["triplet_v3_structure_loss_weight"]
        ),
        v3_loss_fn=v3_loss_fn,
    )
    final = {
        "ood_test": final_ood_test,
        "seen_test": final_seen_test,
        "ood_val_objective": final_ood_val_objective,
        "source_mapping_majority_agreement": final_source_mapping_agreement,
    }
    if source_eval_enabled:
        final["source_val"] = evaluate_content_recognition(
            v3,
            config["source_replay_val_dir"],
            current_code_to_label=current_source_code_to_label,
            max_pages=int(config.get("source_replay_val_max_pages", 0)),
            **recognition_kwargs,
        )
        final["source_val_v3_loss"] = evaluate_v3_page_loss(
            v3, source_v3_loss_fn, source_val_loader
        )
        final["source_assignment_agreement"] = assignment_agreement(
            source_reference_indices,
            collect_page_code_indices(v3, source_val_loader),
        )
    write_confusion(
        run_dir / "vis" / "ood_confusion_final.png",
        final_ood_test["confusion"],
        f"AGUSA OOD final current mapping: {mode}",
        content_symbols=content_symbols,
    )
    write_confusion(
        run_dir / "vis" / "ood_confusion_final_fixed.png",
        final_ood_test["fixed_confusion"],
        f"AGUSA OOD final fixed mapping: {mode}",
        content_symbols=content_symbols,
    )
    encoder_drift = _parameter_drift_stats(v3.model.encoder, initial_encoder)
    decoder_drift = _parameter_drift_stats(v3.model.decoder, initial_decoder)
    codebook_drift = _tensor_drift_stats(v3.model.vq.codebook, initial_codebook)
    plus_drift_stats = _parameter_drift_stats(addition_model, initial_plus_params)
    summary = {
        "adaptation_mode": mode,
        "source_replay_enabled": source_replay_enabled,
        "v3_adaptation_scope": adaptation_scope,
        "train_plus_during_adaptation": train_plus,
        "source_update_codebook": bool(config.get("source_update_codebook", True)),
        "ood_update_codebook": bool(config.get("ood_update_codebook", False)),
        "baseline": baseline,
        "final": final,
        "delta_ood_test_operation": final_ood_test["operation_accuracy"] - baseline_ood_test["operation_accuracy"],
        "delta_ood_test_all": final_ood_test["all_accuracy"] - baseline_ood_test["all_accuracy"],
        "delta_ood_test_au": final_ood_test["au_accuracy"] - baseline_ood_test["au_accuracy"],
        "delta_ood_test_az": final_ood_test["az_accuracy"] - baseline_ood_test["az_accuracy"],
        "seen_retention_delta_operation": final_seen_test["operation_accuracy"] - baseline_seen_test["operation_accuracy"],
        "seen_retention_delta_au": final_seen_test["au_accuracy"] - baseline_seen_test["au_accuracy"],
        "teacher": teacher_metadata,
        "best_label_free_val_objective": best_value,
        "encoder_drift": encoder_drift,
        "decoder_drift": decoder_drift,
        "codebook_drift": codebook_drift,
        "plus_drift": plus_drift_stats,
        "codebook_max_abs_drift": codebook_drift["max_abs"],
        "plus_max_abs_drift": _max_state_drift(addition_model, initial_plus),
    }
    save_json(summary, run_dir / "adaptation_summary.json")

    latest_v3_state = _move_to_cpu(v3.model.state_dict())
    latest_addition_state = _move_to_cpu(addition_model.state_dict())
    best_state = torch.load(best_checkpoint_path, map_location=device)
    v3.model.load_state_dict(best_state["v3_model"])
    addition_model.load_state_dict(best_state["addition_model"])
    best_source_mapping = estimate_adaptation_source_mapping(v3, config)
    current_source_code_to_label.clear()
    current_source_code_to_label.update(mapping_to_int_labels(best_source_mapping))
    current_source_label_to_code.clear()
    current_source_label_to_code.update(
        label_majority_codes_from_mapping(best_source_mapping)
    )
    save_json(
        best_source_mapping,
        run_dir / "source_code_to_letter_mapping_best_1.json",
    )
    best_source_mapping_agreement = compare_code_majority_mappings(
        fixed_source_code_to_label, current_source_code_to_label
    )
    best_ood_test = evaluate_content_recognition(
        v3,
        config["ood_test_dir"],
        current_code_to_label=current_source_code_to_label,
        max_pages=int(config.get("ood_test_max_pages", 0)),
        **recognition_kwargs,
    )
    best_ood_val = evaluate_content_recognition(
        v3,
        config["ood_val_dir"],
        current_code_to_label=current_source_code_to_label,
        max_pages=int(config.get("val_max_pages", 0)),
        **recognition_kwargs,
    )
    best_seen_test = evaluate_content_recognition(
        v3,
        config["seen_test_dir"],
        current_code_to_label=current_source_code_to_label,
        max_pages=int(config.get("seen_test_max_pages", 0)),
        **recognition_kwargs,
    )
    best_evaluation = {
        "checkpoint": "best_1.pt",
        "step": int(best_state["step"]),
        "label_free_val_objective": float(best_state["val_objective"]),
        "ood_val_objective": evaluate_adaptation_objective(
            v3,
            addition_model,
            val_loader,
            triplets,
            mode=mode,
            triplets_per_page=int(config["addition_triplets_per_page"]),
            mse_weight=float(config["plus_loss_weight"]),
            l1_weight=float(config["plus_l1_loss_weight"]),
            prediction_loss_mode=prediction_loss_mode,
            target_vq_ce_weight=target_vq_ce_weight,
            pred_commit_weight=pred_commit_weight,
            current_code_to_label=current_source_code_to_label,
            label_to_majority_code=current_source_label_to_code,
            fixed_code_to_label=fixed_source_code_to_label,
            ood_self_recon_weight=float(config["ood_self_recon_loss_weight"]),
            predicted_image_recon_weight=float(
                config["predicted_image_recon_loss_weight"]
            ),
            triplet_self_recon_weight=float(
                config["triplet_self_recon_loss_weight"]
            ),
            triplet_v3_structure_weight=float(
                config["triplet_v3_structure_loss_weight"]
            ),
            v3_loss_fn=v3_loss_fn,
        ),
        "ood_test": _compact_content_evaluation(best_ood_test),
        "seen_test": _compact_content_evaluation(best_seen_test),
        "source_mapping_majority_agreement": best_source_mapping_agreement,
        "delta_ood_test_au": (
            best_ood_test["au_accuracy"] - baseline_ood_test["au_accuracy"]
        ),
        "seen_retention_delta_au": (
            best_seen_test["au_accuracy"] - baseline_seen_test["au_accuracy"]
        ),
        "encoder_drift": _parameter_drift_stats(v3.model.encoder, initial_encoder),
        "decoder_drift": _parameter_drift_stats(v3.model.decoder, initial_decoder),
        "codebook_drift": _tensor_drift_stats(
            v3.model.vq.codebook, initial_codebook
        ),
        "plus_max_abs_drift": _max_state_drift(addition_model, initial_plus),
    }
    if source_eval_enabled:
        best_source_val = evaluate_content_recognition(
            v3,
            config["source_replay_val_dir"],
            current_code_to_label=current_source_code_to_label,
            max_pages=int(config.get("source_replay_val_max_pages", 0)),
            **recognition_kwargs,
        )
        best_evaluation["source_val"] = _compact_content_evaluation(best_source_val)
        best_evaluation["source_val_v3_loss"] = evaluate_v3_page_loss(
            v3, source_v3_loss_fn, source_val_loader
        )
        best_evaluation["source_assignment_agreement"] = assignment_agreement(
            source_reference_indices,
            collect_page_code_indices(v3, source_val_loader),
        )
    save_json(best_evaluation, run_dir / "best_1_evaluation.json")
    if bool(config["adaptation_visual_enabled"]):
        best_step = int(best_state["step"])
        write_adaptation_visual_bundle(
            v3=v3,
            addition_model=addition_model,
            config=config,
            run_dir=run_dir,
            tag=adaptation_visual_tag(kind="best", step=best_step),
            state_label=f"best checkpoint (step {best_step})",
            current_source_mapping=best_source_mapping,
            recognition=best_ood_val,
        )
    v3.model.load_state_dict(latest_v3_state)
    addition_model.load_state_dict(latest_addition_state)
    return run_dir


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--config", required=True)
    parser.add_argument("--run_name", default=None)
    parser.add_argument("--source_plus_checkpoint", default=None)
    parser.add_argument("--adaptation_mode", choices=sorted(ADAPTATION_MODES), default=None)
    parser.add_argument(
        "--adaptation_prediction_loss",
        choices=sorted(ADAPTATION_PREDICTION_LOSSES),
        default=None,
    )
    parser.add_argument("--max_steps", type=int, default=None)
    parser.add_argument("--eval_interval", type=int, default=None)
    parser.add_argument("--seed", type=int, default=None)
    parser.add_argument("--device", default=None)
    parser.add_argument("--ood_adapt_dir", default=None)
    parser.add_argument("--ood_val_dir", default=None)
    parser.add_argument("--ood_test_dir", default=None)
    parser.add_argument("--ood_test_max_pages", type=int, default=None)
    parser.add_argument("--val_max_pages", type=int, default=None)
    parser.add_argument("--mapping_max_pages", type=int, default=None)
    parser.add_argument("--seen_test_max_pages", type=int, default=None)
    parser.add_argument("--source_replay_val_max_pages", type=int, default=None)
    parser.add_argument("--target_grad_weight", type=float, default=None)
    parser.add_argument("--target_grad_start_step", type=int, default=None)
    parser.add_argument("--target_grad_warmup_steps", type=int, default=None)
    parser.add_argument("--target_vq_ce_loss_weight", type=float, default=None)
    parser.add_argument("--pred_commit_loss_weight", type=float, default=None)
    parser.add_argument("--source_v3_loss_weight", type=float, default=None)
    parser.add_argument("--ood_self_recon_loss_weight", type=float, default=None)
    parser.add_argument("--predicted_image_recon_loss_weight", type=float, default=None)
    parser.add_argument("--triplet_self_recon_loss_weight", type=float, default=None)
    parser.add_argument("--triplet_v3_structure_loss_weight", type=float, default=None)
    parser.add_argument("--v3_adaptation_scope", choices=sorted(V3_ADAPTATION_SCOPES), default=None)
    parser.add_argument("--decoder_adaptation_learning_rate", type=float, default=None)
    parser.add_argument("--resume_checkpoint", default=None)
    parser.add_argument("--no_resume_optimizer", action="store_true")
    parser.add_argument("--disable_teacher_gate", action="store_true")
    parser.add_argument("--disable_baseline_gate", action="store_true")
    args = parser.parse_args()
    config = load_yaml(args.config)
    for key in (
        "run_name",
        "source_plus_checkpoint",
        "adaptation_mode",
        "adaptation_prediction_loss",
        "max_steps",
        "eval_interval",
        "seed",
        "device",
        "ood_adapt_dir",
        "ood_val_dir",
        "ood_test_dir",
        "ood_test_max_pages",
        "val_max_pages",
        "mapping_max_pages",
        "seen_test_max_pages",
        "source_replay_val_max_pages",
        "target_grad_weight",
        "target_grad_start_step",
        "target_grad_warmup_steps",
        "target_vq_ce_loss_weight",
        "pred_commit_loss_weight",
        "source_v3_loss_weight",
        "ood_self_recon_loss_weight",
        "predicted_image_recon_loss_weight",
        "triplet_self_recon_loss_weight",
        "triplet_v3_structure_loss_weight",
        "v3_adaptation_scope",
        "decoder_adaptation_learning_rate",
        "resume_checkpoint",
    ):
        value = getattr(args, key)
        if value is not None:
            config[key] = value
    if args.disable_baseline_gate:
        config["enforce_baseline_gate"] = False
    if args.disable_teacher_gate:
        config["enforce_teacher_gate"] = False
    if args.no_resume_optimizer:
        config["resume_optimizer"] = False
    run_dir = adapt(config)
    print(f"Run saved to {run_dir}")


if __name__ == "__main__":
    main()
