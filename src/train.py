from __future__ import annotations

import argparse
import csv
import json
import math
import random
from copy import deepcopy
from pathlib import Path
from typing import Dict, List

import numpy as np
import torch
import torch.nn.functional as F

from .data import (
    UppercasePageIndex,
    enumerate_int_triplets,
    iter_batches_forever,
    make_number_letter_map,
    make_triplet_loader,
    make_v3_page_loader,
    save_split,
    split_triplets,
)
from .eval import (
    estimate_codebook_mapping,
    evaluate_fixed_codes,
    evaluate_loader,
    evaluate_v3_reconstruction,
    target_vq_cross_entropy,
)
from .plus_model import (
    AdditivePlusNet,
    AdditionModel,
    ContentPlusNet,
    IdentityProjector,
    LearnedProjector,
    NativeVQProjector,
    PCAProjector,
    directional_addition_losses,
    full_symmetry_loss,
    scheduled_target_grad_weight,
)
from .v3_wrapper import FrozenV3, dump_yaml, load_yaml, prepend_sys_path, save_json
from .v3_diagnostics import compute_v3_content_diagnostics
from .visualize import write_visuals


PROJECT_ROOT = Path(__file__).resolve().parents[1]


def resolve_path(path_value: str | Path) -> Path:
    path = Path(path_value)
    if path.is_absolute():
        return path
    return (PROJECT_ROOT / path).resolve()


def resolve_v3_checkpoint(
    v3_config_value: str | Path, checkpoint_value: str | Path
) -> tuple[Path, Path]:
    v3_config_path = resolve_path(v3_config_value)
    checkpoint_text = str(checkpoint_value)
    metadata_names = {
        "best": "best_macro_atom_purity.json",
        "current": "current_checkpoint.json",
    }
    if checkpoint_text not in metadata_names:
        return v3_config_path, resolve_path(checkpoint_value)

    metadata_path = v3_config_path.parent / metadata_names[checkpoint_text]
    if not metadata_path.is_file():
        raise FileNotFoundError(
            f"Cannot resolve V3 checkpoint alias {checkpoint_text!r}: "
            f"metadata does not exist at {metadata_path}."
        )
    payload = json.loads(metadata_path.read_text(encoding="utf-8"))
    checkpoint_name = payload.get("checkpoint")
    if not checkpoint_name:
        raise ValueError(
            f"V3 checkpoint metadata has no 'checkpoint' field: {metadata_path}"
        )
    checkpoint_path = (metadata_path.parent / str(checkpoint_name)).resolve()
    if not checkpoint_path.is_file():
        raise FileNotFoundError(
            f"V3 checkpoint alias {checkpoint_text!r} resolved to missing file: "
            f"{checkpoint_path}"
        )
    return v3_config_path, checkpoint_path


def apply_cli_overrides(config: dict, args: argparse.Namespace) -> dict:
    overrides = {
        "max_steps": args.max_steps,
        "batch_size": args.batch_size,
        "eval_interval": args.eval_interval,
        "device": args.device,
        "run_name": args.run_name,
        "v3_config": args.v3_config,
        "v3_checkpoint": args.v3_checkpoint,
        "operation_space": args.operation_space,
        "operation_dim": args.operation_dim,
        "learning_rate": args.learning_rate,
        "weight_decay": args.weight_decay,
        "plus_hidden_dim": args.plus_hidden_dim,
        "plus_hidden_layers": args.plus_hidden_layers,
        "train_input_mode": args.train_input_mode,
        "train_ratio": args.train_ratio,
        "triplet_split_mode": args.triplet_split_mode,
        "plus_loss_weight": args.plus_loss_weight,
        "plus_l1_loss_weight": args.plus_l1_loss_weight,
        "raw_plus_loss_weight": args.raw_plus_loss_weight,
        "pred_commit_loss_weight": args.pred_commit_loss_weight,
        "save_top_k": args.save_top_k,
        "resume_checkpoint": args.resume_checkpoint,
        "resume_optimizer": args.resume_optimizer,
        "train_v3": args.train_v3,
        "v3_learning_rate": args.v3_learning_rate,
        "v3_weight_decay": args.v3_weight_decay,
        "v3_recon_loss_weight": args.v3_recon_loss_weight,
        "v3_loss_weight": args.v3_loss_weight,
        "addition_triplets_per_page": args.addition_triplets_per_page,
        "v3_diag_interval": args.v3_diag_interval,
        "v3_diag_max_pages": args.v3_diag_max_pages,
        "v3_eval_batch_size": args.v3_eval_batch_size,
        "v3_eval_max_batches": args.v3_eval_max_batches,
        "pred_codebook_update_start_step": args.pred_codebook_update_start_step,
        "pred_codebook_update_interval": args.pred_codebook_update_interval,
        "pred_codebook_ema_update_weight": args.pred_codebook_ema_update_weight,
        "pred_codebook_max_l2_from_init": args.pred_codebook_max_l2_from_init,
        "target_grad_weight": args.target_grad_weight,
        "target_grad_start_step": args.target_grad_start_step,
        "target_grad_warmup_steps": args.target_grad_warmup_steps,
    }
    for key, value in overrides.items():
        if value is not None:
            config[key] = value
    return config


def setup_seed(seed: int) -> None:
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)


def choose_device(config_device: str) -> torch.device:
    if config_device == "cuda" and torch.cuda.is_available():
        return torch.device("cuda")
    if config_device == "cuda":
        print("CUDA is not available; using CPU for smoke/debug run.")
    return torch.device("cpu")


def code_mapping_to_number(mapping: Dict[str, object], number_to_letter: Dict[int, str]) -> Dict[int, int]:
    letter_to_number = {letter: number for number, letter in number_to_letter.items()}
    code_to_number: Dict[int, int] = {}
    for code, letter in mapping["code_to_letter"].items():
        if letter in letter_to_number:
            code_to_number[int(code)] = int(letter_to_number[letter])
    return code_to_number


def refresh_codebook_mapping(v3: FrozenV3, config: dict, run_dir: Path, number_to_letter: Dict[int, str], step: int | None = None):
    was_training = v3.model.training
    v3.eval()
    with torch.no_grad():
        mapping = estimate_codebook_mapping(
            v3_wrapper=v3,
            letter_dir=resolve_path(config["letter_train_dir"]),
            batch_size=int(config.get("eval_batch_size", config["batch_size"])),
            fragment_len=int(config["fragment_len"]),
            max_pages=int(config["mapping_max_pages"]),
        )
    save_json(mapping, run_dir / "v3_codebook_mapping.json")
    if step is not None:
        save_json(mapping, run_dir / f"v3_codebook_mapping_step_{step}.json")
    if was_training:
        v3.train()
    return mapping, code_mapping_to_number(mapping, number_to_letter)


def _move_to_cpu(payload):
    if isinstance(payload, torch.Tensor):
        return payload.detach().cpu()
    if isinstance(payload, dict):
        return {key: _move_to_cpu(value) for key, value in payload.items()}
    if isinstance(payload, list):
        return [_move_to_cpu(value) for value in payload]
    if isinstance(payload, tuple):
        return tuple(_move_to_cpu(value) for value in payload)
    return payload


@torch.no_grad()
def fit_pca_projector(
    v3: FrozenV3,
    letter_dir: Path,
    fragment_len: int,
    max_pages: int,
    batch_size: int,
    op_dim: int,
) -> PCAProjector:
    page_index = UppercasePageIndex(letter_dir, fragment_len=fragment_len)
    fragments, _ = page_index.load_all_fragments(max_pages=max_pages)
    content_chunks = []
    for start in range(0, fragments.size(0), batch_size):
        batch = fragments[start : start + batch_size].unsqueeze(1).to(v3.device)
        _, _, content_vq, _, _ = v3.encode_and_quantize(batch)
        content_chunks.append(content_vq.reshape(-1, content_vq.size(-1)).detach())
    content = torch.cat(content_chunks, dim=0).float().cpu()
    mean = content.mean(dim=0)
    centered = content - mean
    _, _, vh = torch.linalg.svd(centered, full_matrices=False)
    components = vh[:op_dim].contiguous()
    return PCAProjector(mean=mean, components=components).to(v3.device)


def build_projector(config: dict, v3: FrozenV3):
    operation_space = str(config.get("operation_space", "identity"))
    content_dim = int(config["content_dim"])
    op_dim = int(config.get("operation_dim", content_dim))
    if operation_space == "identity":
        return IdentityProjector(content_dim=content_dim).to(v3.device)
    if operation_space == "native_vq":
        configured_dim = int(config.get("operation_dim", v3.native_vq_dim))
        if configured_dim != v3.native_vq_dim:
            raise ValueError(
                f"operation_dim={configured_dim} does not match native VQ dim "
                f"{v3.native_vq_dim}."
            )
        return NativeVQProjector(content_dim=v3.native_vq_dim).to(v3.device)
    if operation_space == "pca":
        if not 0 < op_dim <= content_dim:
            raise ValueError(f"operation_dim={op_dim} must be in [1, {content_dim}] for PCA.")
        return fit_pca_projector(
            v3=v3,
            letter_dir=resolve_path(config["letter_train_dir"]),
            fragment_len=int(config["fragment_len"]),
            max_pages=int(config.get("projector_fit_max_pages", config["mapping_max_pages"])),
            batch_size=int(config.get("eval_batch_size", config["batch_size"])),
            op_dim=op_dim,
        )
    if operation_space == "learned":
        if not 0 < op_dim:
            raise ValueError("operation_dim must be positive for learned projector.")
        return LearnedProjector(
            content_dim=content_dim,
            op_dim=op_dim,
            hidden_dim=int(config.get("projector_hidden_dim", 1024)),
            hidden_layers=int(config.get("projector_hidden_layers", 1)),
        ).to(v3.device)
    raise ValueError(
        f"Unknown operation_space={operation_space!r}. "
        "Use identity, native_vq, pca, or learned."
    )


@torch.no_grad()
def encode_fixed_codes(v3: FrozenV3, loader, use_native_vq: bool = False) -> dict:
    content_chunks = []
    index_chunks = []
    number_chunks = []
    for batch in loader:
        images = batch["images"].to(v3.device, non_blocking=True)
        if use_native_vq:
            _, _, _, content_vq, indices, _ = v3.encode_and_quantize_native(images)
        else:
            _, _, content_vq, indices, _ = v3.encode_and_quantize(images)
        content_chunks.append(content_vq.detach().cpu())
        index_chunks.append(indices.detach().cpu())
        number_chunks.append(batch["numbers"].detach().cpu())
    return {
        "content_vq": torch.cat(content_chunks, dim=0),
        "target_indices": torch.cat(index_chunks, dim=0),
        "numbers": torch.cat(number_chunks, dim=0),
    }


def sample_fixed_code_batch(fixed_codes: dict, batch_size: int, device: torch.device) -> tuple[torch.Tensor, torch.Tensor]:
    total = int(fixed_codes["content_vq"].size(0))
    sample_size = min(int(batch_size), total)
    indices = torch.randint(total, (sample_size,))
    content_vq = fixed_codes["content_vq"][indices].to(device, non_blocking=True)
    target_indices = fixed_codes["target_indices"][indices].to(device, non_blocking=True)
    return content_vq, target_indices


def make_state(step: int, addition_model, optimizer, config: dict, eval_metrics: dict, v3: FrozenV3 | None = None) -> dict:
    state = {
        "step": step,
        "addition_model": addition_model.state_dict(),
        "plus_model": addition_model.plus_net.state_dict(),
        "optimizer": optimizer.state_dict(),
        "config": config,
        "eval_metrics": {
            key: value
            for key, value in eval_metrics.items()
            if key not in {"heatmap", "heatmap_total", "confusion"}
        },
    }
    if v3 is not None and bool(config.get("train_v3", False)):
        state["v3_model"] = v3.model.state_dict()
    return state


def load_training_checkpoint(
    checkpoint_path: str | Path,
    addition_model,
    optimizer,
    *,
    load_optimizer: bool,
    device: torch.device,
    v3: FrozenV3 | None = None,
    load_v3: bool = True,
) -> int:
    checkpoint = torch.load(resolve_path(checkpoint_path), map_location=device)
    addition_model.load_state_dict(checkpoint["addition_model"])
    if v3 is not None and load_v3 and "v3_model" in checkpoint:
        v3.model.load_state_dict(checkpoint["v3_model"], strict=False)
    if load_optimizer:
        optimizer.load_state_dict(checkpoint["optimizer"])
    return int(checkpoint.get("step", 0))


def set_optimizer_learning_rate(optimizer, learning_rate: float, v3_learning_rate: float | None = None) -> None:
    for group in optimizer.param_groups:
        if group.get("name") == "v3" and v3_learning_rate is not None:
            group["lr"] = float(v3_learning_rate)
        else:
            group["lr"] = float(learning_rate)


def grad_global_norm(parameters) -> float:
    total_sq = 0.0
    for param in parameters:
        if param.grad is None:
            continue
        total_sq += float(param.grad.detach().float().pow(2).sum().item())
    return math.sqrt(total_sq)


def codebook_l2_from_initial(v3: FrozenV3, initial_codebook: torch.Tensor | None) -> float | None:
    if initial_codebook is None:
        return None
    codebook = v3.model.vq.codebook.detach().float().cpu()
    if tuple(codebook.shape) != tuple(initial_codebook.shape):
        return None
    delta = codebook - initial_codebook.float().cpu()
    return float(delta.norm(dim=-1).mean().item())


def prediction_codebook_update_state(config: dict, step: int, codebook_l2: float | None) -> tuple[bool, float | None]:
    if bool(config.get("pred_freeze_codebook", True)):
        return False, None
    start_step = int(config.get("pred_codebook_update_start_step", 0))
    interval = max(int(config.get("pred_codebook_update_interval", 1)), 1)
    if step <= start_step:
        return False, None
    if (step - start_step) % interval != 0:
        return False, None
    max_l2 = config.get("pred_codebook_max_l2_from_init")
    if max_l2 is not None and codebook_l2 is not None and float(codebook_l2) > float(max_l2):
        return False, None
    ema_weight = config.get("pred_codebook_ema_update_weight")
    return True, (None if ema_weight is None else float(ema_weight))


V3_DIAGNOSTIC_METRIC_KEYS = [
    "v3_diag_ran",
    "v3_diag_max_pages",
    "v3_diag_fragment_count",
    "v3_diag_page_count",
    "v3_diag_observed_code_count",
    "v3_diag_label_majority_micro_purity",
    "v3_diag_code_majority_micro_purity",
    "v3_diag_label_coverage",
    "v3_diag_unique_majority_codes",
    "v3_diag_unique_majority_code_fraction",
    "v3_diag_one_to_one_label_fraction",
    "v3_diag_one_to_one_score",
    "v3_diag_observed_style_count",
    "v3_diag_content_style_majority_micro_purity",
    "v3_diag_content_style_chance_purity",
    "v3_diag_content_style_leakage_over_chance",
    "v3_diag_codebook_mean_norm",
    "v3_diag_codebook_std_norm",
    "v3_diag_codebook_min_norm",
    "v3_diag_codebook_max_norm",
    "v3_diag_codebook_l2_from_init",
    "v3_diag_codebook_rms_from_init",
    "v3_diag_codebook_max_l2_from_init",
]


def flatten_v3_diagnostics(payload: dict | None) -> dict:
    if payload is None:
        return {key: (False if key == "v3_diag_ran" else None) for key in V3_DIAGNOSTIC_METRIC_KEYS}
    summary = payload["summary"]
    row = {key: None for key in V3_DIAGNOSTIC_METRIC_KEYS}
    row.update(
        {
            "v3_diag_ran": bool(summary.get("ran", True)),
            "v3_diag_max_pages": summary.get("max_pages"),
            "v3_diag_fragment_count": summary.get("fragment_count"),
            "v3_diag_page_count": summary.get("page_count"),
            "v3_diag_observed_code_count": summary.get("observed_code_count"),
            "v3_diag_label_majority_micro_purity": summary.get("label_majority_micro_purity"),
            "v3_diag_code_majority_micro_purity": summary.get("code_majority_micro_purity"),
            "v3_diag_label_coverage": summary.get("label_coverage"),
            "v3_diag_unique_majority_codes": summary.get("unique_majority_codes"),
            "v3_diag_unique_majority_code_fraction": summary.get("unique_majority_code_fraction"),
            "v3_diag_one_to_one_label_fraction": summary.get("one_to_one_label_fraction"),
            "v3_diag_one_to_one_score": summary.get("one_to_one_score"),
            "v3_diag_observed_style_count": summary.get("observed_style_count"),
            "v3_diag_content_style_majority_micro_purity": summary.get("content_style_majority_micro_purity"),
            "v3_diag_content_style_chance_purity": summary.get("content_style_chance_purity"),
            "v3_diag_content_style_leakage_over_chance": summary.get("content_style_leakage_over_chance"),
            "v3_diag_codebook_mean_norm": summary.get("codebook_mean_norm"),
            "v3_diag_codebook_std_norm": summary.get("codebook_std_norm"),
            "v3_diag_codebook_min_norm": summary.get("codebook_min_norm"),
            "v3_diag_codebook_max_norm": summary.get("codebook_max_norm"),
            "v3_diag_codebook_l2_from_init": summary.get("codebook_l2_from_init"),
            "v3_diag_codebook_rms_from_init": summary.get("codebook_rms_from_init"),
            "v3_diag_codebook_max_l2_from_init": summary.get("codebook_max_l2_from_init"),
        }
    )
    return row


def should_run_v3_diagnostics(step: int, start_step: int, max_steps: int, interval: int) -> bool:
    if step == start_step + 1 or step == max_steps:
        return True
    return interval > 0 and step % interval == 0


V3_LOSS_METRIC_KEYS = [
    "v3_total_loss",
    "v3_recon_loss",
    "v3_content_loss",
    "v3_style_loss",
    "v3_sample_loss",
    "v3_fragment_loss",
    "v3_cross_batch_loss",
    "v3_cross_frag_loss",
    "v3_commit_loss",
]


def build_v3_loss(v3: FrozenV3):
    with prepend_sys_path(v3.v3_root):
        from model.v3_loss import V3Loss

    return V3Loss(v3.config["loss_config"])


def flatten_v3_losses(prefix: str, losses: dict | None) -> dict:
    row = {f"{prefix}_{key}": None for key in V3_LOSS_METRIC_KEYS}
    if losses is None:
        return row
    aliases = {
        "v3_total_loss": "total_loss",
        "v3_recon_loss": "recon_loss",
        "v3_content_loss": "content_loss",
        "v3_style_loss": "style_loss",
        "v3_sample_loss": "sample_loss",
        "v3_fragment_loss": "fragment_loss",
        "v3_cross_batch_loss": "cross_batch_loss",
        "v3_cross_frag_loss": "cross_frag_loss",
        "v3_commit_loss": "commit_loss",
    }
    for metric_key, loss_key in aliases.items():
        value = losses.get(loss_key)
        if value is not None:
            row[f"{prefix}_{metric_key}"] = float(value.detach().item() if isinstance(value, torch.Tensor) else value)
    return row


def flatten_v3_eval_losses(prefix: str, payload: dict | None) -> dict:
    row = {f"{prefix}_{key}": None for key in V3_LOSS_METRIC_KEYS}
    row[f"{prefix}_v3_count"] = None
    if payload is None:
        return row
    for key in V3_LOSS_METRIC_KEYS:
        row[f"{prefix}_{key}"] = payload.get(key)
    row[f"{prefix}_v3_count"] = payload.get("count")
    return row


def sample_page_addition_batch(
    *,
    content_vq: torch.Tensor,
    target_indices: torch.Tensor,
    content_labels: torch.Tensor,
    triplets: torch.Tensor,
    triplets_per_page: int,
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    batch_size = int(content_vq.size(0))
    sample_count = max(int(triplets_per_page), 1)
    sampled = torch.randint(
        low=0,
        high=int(triplets.size(0)),
        size=(batch_size, sample_count),
        device=content_vq.device,
    )
    sampled_triplets = triplets[sampled]
    label_matches = content_labels[:, None, None, :] == sampled_triplets[:, :, :, None]
    if not bool(label_matches.any(dim=-1).all().item()):
        raise ValueError("A V3 page sample is missing at least one requested addition label.")
    positions = label_matches.float().argmax(dim=-1)
    page_idx = torch.arange(batch_size, device=content_vq.device)[:, None, None].expand_as(positions)
    gathered_content = content_vq[page_idx, positions].reshape(-1, 3, content_vq.size(-1))
    gathered_indices = target_indices[page_idx, positions].reshape(-1, 3)
    gathered_numbers = sampled_triplets.reshape(-1, 3)
    return gathered_content, gathered_indices, gathered_numbers


@torch.no_grad()
def evaluate_v3_page_loss(v3: FrozenV3, v3_loss_fn, loader, max_batches: int = 0) -> dict:
    was_training = v3.model.training
    v3.eval()
    totals = {key: 0.0 for key in V3_LOSS_METRIC_KEYS}
    count = 0
    for batch_idx, batch in enumerate(loader):
        if max_batches > 0 and batch_idx >= max_batches:
            break
        images = batch["images"].to(v3.device, non_blocking=True)
        outputs, emb_c, emb_c_vq, _, vq_commit_loss, emb_s = v3.model(images, freeze_codebook=True)
        losses = v3_loss_fn.compute_loss(outputs, emb_c, emb_c_vq, vq_commit_loss, emb_s, images)
        batch_size = int(images.size(0))
        flattened = flatten_v3_losses("", losses)
        for key in V3_LOSS_METRIC_KEYS:
            value = flattened[f"_{key}"]
            if value is not None:
                totals[key] += float(value) * batch_size
        count += batch_size
    if was_training:
        v3.train()
    result = {key: (totals[key] / max(count, 1)) for key in V3_LOSS_METRIC_KEYS}
    result["count"] = count
    return result


def build_optimizer(addition_model, v3: FrozenV3, config: dict):
    param_groups = [
        {
            "name": "addition",
            "params": list(addition_model.parameters()),
            "lr": float(config["learning_rate"]),
            "weight_decay": float(config["weight_decay"]),
        }
    ]
    if bool(config.get("train_v3", False)):
        v3_params = [param for param in v3.model.parameters() if param.requires_grad]
        if not v3_params:
            raise ValueError("train_v3=true but no V3 parameters are trainable.")
        param_groups.append(
            {
                "name": "v3",
                "params": v3_params,
                "lr": float(config.get("v3_learning_rate", config["learning_rate"])),
                "weight_decay": float(config.get("v3_weight_decay", config["weight_decay"])),
            }
        )
    return torch.optim.AdamW(param_groups)


class TopKCheckpoints:
    def __init__(self, run_dir: Path, k: int):
        self.run_dir = run_dir
        self.k = int(k)
        self.records: List[tuple[float, int, dict]] = []
        self._load_existing()
        self._remove_stale_files()

    def _load_existing(self) -> None:
        if self.k <= 0:
            return
        for path in sorted(self.run_dir.glob("best_*.pt")):
            try:
                rank = int(path.stem.split("_", 1)[1])
            except (IndexError, ValueError):
                continue
            if rank > self.k:
                continue
            state = torch.load(path, map_location="cpu")
            eval_metrics = state.get("eval_metrics", {})
            if "loss" not in eval_metrics:
                continue
            self.records.append((float(eval_metrics["loss"]), int(state.get("step", 0)), state))
        self.records.sort(key=lambda item: (item[0], item[1]))
        self.records = self.records[: self.k]

    def _remove_stale_files(self) -> None:
        for path in self.run_dir.glob("best_*.pt"):
            try:
                rank = int(path.stem.split("_", 1)[1])
            except (IndexError, ValueError):
                continue
            if rank > self.k:
                path.unlink(missing_ok=True)

    def update(self, metric: float, step: int, state: dict) -> None:
        state_cpu = _move_to_cpu(deepcopy(state))
        self.records.append((float(metric), int(step), state_cpu))
        self.records.sort(key=lambda item: (item[0], item[1]))
        self.records = self.records[: self.k]
        for idx, (_, _, record_state) in enumerate(self.records, start=1):
            torch.save(record_state, self.run_dir / f"best_{idx}.pt")


def append_metrics(metrics_csv: Path, metrics_jsonl: Path, row: dict) -> None:
    write_header = not metrics_csv.exists()
    with metrics_csv.open("a", newline="", encoding="utf-8") as f:
        writer = csv.DictWriter(f, fieldnames=list(row.keys()))
        if write_header:
            writer.writeheader()
        writer.writerow(row)
    with metrics_jsonl.open("a", encoding="utf-8") as f:
        f.write(json.dumps(row) + "\n")


def flatten_eval(prefix: str, payload: dict) -> dict:
    return {
        f"{prefix}_loss": payload["loss"],
        f"{prefix}_plus_loss": payload["plus_loss"],
        f"{prefix}_plus_l1_loss": payload["plus_l1_loss"],
        f"{prefix}_raw_plus_loss": payload["raw_plus_loss"],
        f"{prefix}_target_vq_ce_loss": payload["target_vq_ce_loss"],
        f"{prefix}_projector_recon_loss": payload["projector_recon_loss"],
        f"{prefix}_symmetry_loss": payload["symmetry_loss"],
        f"{prefix}_commit_loss": payload["commit_loss"],
        f"{prefix}_code_accuracy": payload["code_accuracy"],
        f"{prefix}_number_accuracy": payload["number_accuracy"],
        f"{prefix}_count": payload["count"],
    }


def train(config: dict) -> Path:
    setup_seed(int(config["seed"]))
    device = choose_device(str(config.get("device", "cuda")))
    run_dir = resolve_path(config["output_root"]) / str(config["run_name"])
    run_dir.mkdir(parents=True, exist_ok=True)
    metrics_csv = run_dir / "metrics.csv"
    metrics_jsonl = run_dir / "metrics.jsonl"

    config = dict(config)
    config["resolved_run_dir"] = str(run_dir)
    dump_yaml(config, run_dir / "config.yaml")

    number_to_letter = make_number_letter_map(int(config["number_min"]), int(config["number_max"]))
    save_json({str(k): v for k, v in number_to_letter.items()}, run_dir / "number_letter_map.json")

    triplets = enumerate_int_triplets(int(config["number_min"]), int(config["number_max"]))
    triplet_split_mode = str(config.get("triplet_split_mode", "random"))
    if triplet_split_mode == "random":
        train_triplets, eval_triplets = split_triplets(
            triplets=triplets,
            train_ratio=float(config["train_ratio"]),
            seed=int(config["split_seed"]),
        )
    elif triplet_split_mode == "all":
        train_triplets = list(triplets)
        eval_triplets = list(triplets)
    else:
        raise ValueError("triplet_split_mode must be 'random' or 'all'.")
    save_split(run_dir / "split.json", train_triplets, eval_triplets)

    pin_memory = bool(config.get("pin_memory", False))
    dataloader_prefetch_factor = config.get("dataloader_prefetch_factor")
    train_input_mode = str(config.get("train_input_mode", "image"))
    if train_input_mode not in {"image", "fixed_v3_codes", "v3_page_sync"}:
        raise ValueError("train_input_mode must be 'image', 'fixed_v3_codes', or 'v3_page_sync'.")
    if train_input_mode == "v3_page_sync":
        train_loader = make_v3_page_loader(
            letter_dir=resolve_path(config["letter_train_dir"]),
            batch_size=int(config["batch_size"]),
            fragment_len=int(config["fragment_len"]),
            n_fragments=int(config.get("v3_n_fragments", 26)),
            deterministic=False,
            sample_seed=int(config["seed"]),
            shuffle=True,
            num_workers=int(config["num_workers"]),
            pin_memory=pin_memory,
            prefetch_factor=dataloader_prefetch_factor,
        )
    else:
        train_loader = make_triplet_loader(
            triplets=train_triplets,
            letter_dir=resolve_path(config["letter_train_dir"]),
            number_to_letter=number_to_letter,
            batch_size=int(config["batch_size"]),
            fragment_len=int(config["fragment_len"]),
            deterministic=False,
            sample_seed=int(config["seed"]),
            shuffle=True,
            num_workers=int(config["num_workers"]),
            pin_memory=pin_memory,
            prefetch_factor=dataloader_prefetch_factor,
        )
    train_eval_loader = make_triplet_loader(
        triplets=train_triplets,
        letter_dir=resolve_path(config["letter_train_dir"]),
        number_to_letter=number_to_letter,
        batch_size=int(config.get("eval_batch_size", config["batch_size"])),
        fragment_len=int(config["fragment_len"]),
        deterministic=True,
        sample_seed=int(config["seed"]) + 10000,
        shuffle=False,
        num_workers=0,
    )
    train_v3_eval_loader = None
    eval_v3_page_loader = None
    if train_input_mode == "v3_page_sync":
        train_v3_eval_loader = make_v3_page_loader(
            letter_dir=resolve_path(config["letter_train_dir"]),
            batch_size=int(config.get("v3_eval_batch_size", config["batch_size"])),
            fragment_len=int(config["fragment_len"]),
            n_fragments=int(config.get("v3_n_fragments", 26)),
            deterministic=True,
            sample_seed=int(config["seed"]) + 30000,
            shuffle=False,
            num_workers=0,
            pin_memory=pin_memory,
        )
        eval_v3_page_loader = make_v3_page_loader(
            letter_dir=resolve_path(config.get("letter_val_dir", config["letter_eval_dir"])),
            batch_size=int(config.get("v3_eval_batch_size", config["batch_size"])),
            fragment_len=int(config["fragment_len"]),
            n_fragments=int(config.get("v3_n_fragments", 26)),
            deterministic=True,
            sample_seed=int(config["seed"]) + 40000,
            shuffle=False,
            num_workers=0,
            pin_memory=pin_memory,
        )
    eval_loader = make_triplet_loader(
        triplets=eval_triplets,
        letter_dir=resolve_path(config["letter_eval_dir"]),
        number_to_letter=number_to_letter,
        batch_size=int(config.get("eval_batch_size", config["batch_size"])),
        fragment_len=int(config["fragment_len"]),
        deterministic=True,
        sample_seed=int(config["seed"]) + 20000,
        shuffle=False,
        num_workers=0,
    )

    train_v3 = bool(config.get("train_v3", False))
    v3_config_path, v3_checkpoint_path = resolve_v3_checkpoint(
        config["v3_config"], config["v3_checkpoint"]
    )
    config["resolved_v3_config"] = str(v3_config_path)
    config["resolved_v3_checkpoint"] = str(v3_checkpoint_path)
    dump_yaml(config, run_dir / "config.yaml")
    v3 = FrozenV3(
        v3_root=resolve_path(config["v3_root"]),
        v3_config_path=v3_config_path,
        v3_checkpoint_path=v3_checkpoint_path,
        device=device,
        trainable=train_v3,
        freeze_codebook=bool(config.get("v3_freeze_codebook", not train_v3)),
    )
    if int(config["content_dim"]) != v3.content_dim:
        raise ValueError(f"content_dim={config['content_dim']} does not match V3 d_emb_c={v3.content_dim}.")
    if train_v3 and train_input_mode != "v3_page_sync":
        raise ValueError("train_v3=true now requires train_input_mode='v3_page_sync' to preserve V3's same-style sample assumption.")

    initial_v3_codebook = None
    if train_v3:
        initial_v3_codebook = v3.model.vq.codebook.detach().float().cpu().clone()
    v3_loss_fn = build_v3_loss(v3) if train_input_mode == "v3_page_sync" else None

    mapping, code_to_number = refresh_codebook_mapping(v3, config, run_dir, number_to_letter)

    projector = build_projector(config, v3)
    config["resolved_operation_space"] = str(config.get("operation_space", "identity"))
    config["resolved_operation_dim"] = int(getattr(projector, "op_dim", config["content_dim"]))
    prediction_mode = str(config.get("prediction_mode", "content"))
    if prediction_mode not in {"content", "code_logits"}:
        raise ValueError("prediction_mode must be 'content' or 'code_logits'.")
    config["resolved_prediction_mode"] = prediction_mode
    plus_operator = str(config.get("plus_operator", "mlp"))
    if plus_operator not in {"mlp", "additive"}:
        raise ValueError("plus_operator must be 'mlp' or 'additive'.")
    if plus_operator == "additive" and prediction_mode != "content":
        raise ValueError("plus_operator='additive' currently requires prediction_mode='content'.")
    config["resolved_plus_operator"] = plus_operator
    n_vq_codes = int(v3.model.vq.codebook.size(0))
    plus_output_dim = n_vq_codes if prediction_mode == "code_logits" else int(config["resolved_operation_dim"])
    dump_yaml(config, run_dir / "config.yaml")
    if plus_operator == "additive":
        plus_net = AdditivePlusNet(
            content_dim=int(config["resolved_operation_dim"]),
            learn_scale=bool(config.get("additive_learn_scale", True)),
            learn_bias=bool(config.get("additive_learn_bias", True)),
        )
    else:
        plus_net = ContentPlusNet(
            content_dim=int(config["resolved_operation_dim"]),
            hidden_dim=int(config["plus_hidden_dim"]),
            hidden_layers=int(config["plus_hidden_layers"]),
            output_dim=plus_output_dim,
        )
    addition_model = AdditionModel(
        projector=projector,
        plus_net=plus_net,
        prediction_mode=prediction_mode,
    ).to(device)
    optimizer = build_optimizer(addition_model, v3, config)
    start_step = 0
    if config.get("resume_checkpoint"):
        start_step = load_training_checkpoint(
            config["resume_checkpoint"],
            addition_model,
            optimizer,
            load_optimizer=bool(config.get("resume_optimizer", False)),
            device=device,
            v3=v3,
            load_v3=bool(config.get("resume_v3", train_v3)),
        )
        set_optimizer_learning_rate(
            optimizer,
            float(config["learning_rate"]),
            float(config.get("v3_learning_rate", config["learning_rate"])),
        )
        config["resolved_resume_step"] = start_step
        dump_yaml(config, run_dir / "config.yaml")
        if start_step >= int(config["max_steps"]):
            raise ValueError(f"resume step {start_step} must be below max_steps={config['max_steps']}.")
    topk = TopKCheckpoints(run_dir=run_dir, k=int(config["save_top_k"]))
    train_iter = iter_batches_forever(train_loader)
    fixed_train_codes = None
    fixed_eval_codes = None
    if train_input_mode == "fixed_v3_codes":
        fixed_train_codes = encode_fixed_codes(
            v3, train_eval_loader, use_native_vq=addition_model.uses_native_vq
        )
        fixed_eval_codes = encode_fixed_codes(
            v3, eval_loader, use_native_vq=addition_model.uses_native_vq
        )

    use_symmetry = bool(config["use_symmetry"])
    plus_loss_weight = float(config["plus_loss_weight"])
    plus_l1_loss_weight = float(config.get("plus_l1_loss_weight", 0.0))
    target_grad_weight = float(config.get("target_grad_weight", 0.0))
    target_grad_start_step = int(config.get("target_grad_start_step", 0))
    target_grad_warmup_steps = int(config.get("target_grad_warmup_steps", 0))
    if target_grad_weight < 0:
        raise ValueError("target_grad_weight must be non-negative.")
    if target_grad_start_step < 0 or target_grad_warmup_steps < 0:
        raise ValueError("target-gradient schedule steps must be non-negative.")
    if target_grad_weight > 0 and not train_v3:
        raise ValueError("target_grad_weight > 0 requires train_v3: true.")
    if target_grad_weight > 0 and train_input_mode == "fixed_v3_codes":
        raise ValueError("target gradients require image-backed V3 codes, not fixed_v3_codes.")
    raw_plus_loss_weight = float(config.get("raw_plus_loss_weight", 0.0))
    symmetry_loss_weight = float(config["symmetry_loss_weight"])
    pred_commit_loss_weight = float(config["pred_commit_loss_weight"])
    target_vq_ce_loss_weight = float(config.get("target_vq_ce_loss_weight", 0.0))
    target_vq_ce_temperature = float(config.get("target_vq_ce_temperature", 1.0))
    target_vq_ce_mode = str(config.get("target_vq_ce_mode", "hard"))
    if target_vq_ce_mode not in {"hard", "soft"}:
        raise ValueError("target_vq_ce_mode must be 'hard' or 'soft'.")
    target_vq_soft_temperature = float(config.get("target_vq_soft_temperature", 1.0))
    target_vq_soft_top_k = int(config.get("target_vq_soft_top_k", 0))
    projector_recon_loss_weight = float(config.get("projector_recon_loss_weight", 0.0))
    v3_recon_loss_weight = float(config.get("v3_recon_loss_weight", 0.0))
    v3_loss_weight = float(config.get("v3_loss_weight", 0.0))
    v3_diag_interval = int(config.get("v3_diag_interval", config["eval_interval"]))
    v3_diag_max_pages = int(config.get("v3_diag_max_pages", config["mapping_max_pages"]))
    addition_triplets_per_page = int(config.get("addition_triplets_per_page", 1))
    train_triplets_tensor = torch.tensor(train_triplets, dtype=torch.long, device=device)
    max_steps = int(config["max_steps"])
    eval_interval = int(config["eval_interval"])

    for step in range(start_step + 1, max_steps + 1):
        addition_model.train()
        if train_v3:
            v3.train()
        v3_losses = None
        v3_total_loss = torch.zeros((), device=device)
        if train_input_mode == "fixed_v3_codes":
            content_vq, target_indices = sample_fixed_code_batch(
                fixed_train_codes,
                batch_size=int(config["batch_size"]),
                device=device,
            )
            v3_recon_loss = torch.zeros((), device=device)
        elif train_input_mode == "v3_page_sync":
            batch = next(train_iter)
            images = batch["images"].to(device, non_blocking=True)
            content_labels = batch["content_labels"].to(device, non_blocking=True)
            outputs, emb_c, page_content_vq, page_target_indices, vq_commit_loss, emb_s = v3.model(
                images,
                freeze_codebook=bool(config.get("v3_freeze_codebook", not train_v3)),
            )
            v3_losses = v3_loss_fn.compute_loss(
                outputs,
                emb_c,
                page_content_vq,
                vq_commit_loss,
                emb_s,
                images,
            )
            v3_total_loss = v3_losses["total_loss"]
            v3_recon_loss = v3_losses["recon_loss"]
            page_addition_content = (
                v3.native_vq_from_indices(emb_c, page_target_indices)
                if addition_model.uses_native_vq
                else page_content_vq
            )
            content_vq, target_indices, _ = sample_page_addition_batch(
                content_vq=page_addition_content,
                target_indices=page_target_indices,
                content_labels=content_labels,
                triplets=train_triplets_tensor,
                triplets_per_page=addition_triplets_per_page,
            )
        else:
            batch = next(train_iter)
            images = batch["images"].to(device, non_blocking=True)
            if addition_model.uses_native_vq:
                if train_v3:
                    (
                        emb_c,
                        emb_s,
                        decoder_content_vq,
                        content_vq,
                        target_indices,
                        _,
                    ) = v3.encode_and_quantize_native(images)
                else:
                    with torch.no_grad():
                        (
                            emb_c,
                            emb_s,
                            decoder_content_vq,
                            content_vq,
                            target_indices,
                            _,
                        ) = v3.encode_and_quantize_native(images)
            else:
                if train_v3:
                    emb_c, emb_s, content_vq, target_indices, _ = v3.encode_and_quantize(images)
                else:
                    with torch.no_grad():
                        emb_c, emb_s, content_vq, target_indices, _ = v3.encode_and_quantize(images)
                decoder_content_vq = content_vq
            v3_recon_loss = torch.zeros((), device=device)
            if v3_recon_loss_weight > 0:
                recon = v3.reconstruct(decoder_content_vq, emb_s)
                v3_recon_loss = F.mse_loss(recon, images)
            if not train_v3:
                content_vq = content_vq.detach()
                target_indices = target_indices.detach()
        a = content_vq[:, 0]
        b = content_vq[:, 1]
        c = content_vq[:, 2]
        codebook_l2_before_step = codebook_l2_from_initial(v3, initial_v3_codebook)
        pred_codebook_update_enabled, pred_codebook_ema_weight = prediction_codebook_update_state(
            config,
            step,
            codebook_l2_before_step,
        )
        pred_raw, pred_vq, _, pred_commit = addition_model.plus_content(
            v3,
            a,
            b,
            freeze_codebook=not pred_codebook_update_enabled,
            ema_update_weight=pred_codebook_ema_weight,
        )
        effective_target_grad_weight = scheduled_target_grad_weight(
            target_grad_weight,
            step,
            start_step=target_grad_start_step,
            warmup_steps=target_grad_warmup_steps,
        )
        directional_losses = directional_addition_losses(
            pred_vq,
            c,
            mse_weight=plus_loss_weight,
            l1_weight=plus_l1_loss_weight,
            target_grad_weight=effective_target_grad_weight,
        )
        plus_loss = directional_losses["pred_mse"]
        plus_l1_loss = directional_losses["pred_l1"]
        target_grad_mse_loss = directional_losses["target_mse"]
        target_grad_l1_loss = directional_losses["target_l1"]
        pred_direction_loss = directional_losses["pred_loss"]
        target_direction_loss = directional_losses["target_loss"]
        raw_plus_loss = torch.zeros((), device=device)
        if raw_plus_loss_weight > 0 and pred_raw.shape == c.shape:
            raw_plus_loss = F.mse_loss(pred_raw, c.detach())
        target_vq_ce_loss = torch.zeros((), device=device)
        if target_vq_ce_loss_weight > 0:
            logits = addition_model.codebook_logits(
                v3,
                pred_raw,
                temperature=target_vq_ce_temperature,
            )
            target_c_indices = target_indices[:, 2].reshape(-1)
            target_vq_ce_loss = target_vq_cross_entropy(
                logits,
                c.detach(),
                target_c_indices,
                v3,
                mode=target_vq_ce_mode,
                soft_temperature=target_vq_soft_temperature,
                soft_top_k=target_vq_soft_top_k,
            )
        projector_recon_loss = torch.zeros((), device=device)
        if projector_recon_loss_weight > 0:
            projector_recon_loss = addition_model.projector_recon_loss(content_vq.reshape(-1, content_vq.size(-1)))
        symmetry_loss = torch.zeros((), device=device)
        symmetry_commit = torch.zeros((), device=device)
        if use_symmetry:
            symmetry_loss, symmetry_commit = full_symmetry_loss(
                addition_model, v3, a, b, c.detach()
            )
        commit_loss = pred_commit + symmetry_commit
        weighted_addition_loss = (
            pred_direction_loss
            + target_direction_loss
            + raw_plus_loss_weight * raw_plus_loss
            + target_vq_ce_loss_weight * target_vq_ce_loss
            + projector_recon_loss_weight * projector_recon_loss
            + symmetry_loss_weight * symmetry_loss
            + pred_commit_loss_weight * commit_loss
        )
        weighted_v3_loss = (
            v3_recon_loss_weight * v3_recon_loss
            + v3_loss_weight * v3_total_loss
        )
        loss = weighted_addition_loss + weighted_v3_loss
        optimizer.zero_grad(set_to_none=True)
        loss.backward()
        optim_plus_grad_norm = grad_global_norm(addition_model.parameters())
        optim_v3_grad_norm = grad_global_norm(v3.model.parameters()) if train_v3 else 0.0
        optimizer.step()
        codebook_l2_after_step = codebook_l2_from_initial(v3, initial_v3_codebook)

        if step == start_step + 1 or step % eval_interval == 0 or step == max_steps:
            v3_diag_payload = None
            if train_v3 and should_run_v3_diagnostics(step, start_step, max_steps, v3_diag_interval):
                v3_diag_payload = compute_v3_content_diagnostics(
                    v3_wrapper=v3,
                    letter_dir=resolve_path(config["letter_train_dir"]),
                    batch_size=int(config.get("eval_batch_size", config["batch_size"])),
                    fragment_len=int(config["fragment_len"]),
                    max_pages=v3_diag_max_pages,
                    number_min=int(config["number_min"]),
                    number_max=int(config["number_max"]),
                    number_to_letter=number_to_letter,
                    initial_codebook=initial_v3_codebook,
                    step=step,
                )
                mapping = v3_diag_payload["mapping"]
                code_to_number = code_mapping_to_number(mapping, number_to_letter)
                save_json(mapping, run_dir / "v3_codebook_mapping.json")
                save_json(mapping, run_dir / f"v3_codebook_mapping_step_{step}.json")
                save_json(v3_diag_payload, run_dir / "v3_diagnostics_latest.json")
                save_json(v3_diag_payload, run_dir / f"v3_diagnostics_step_{step}.json")
            v3.eval()
            eval_kwargs = {
                "addition_model": addition_model,
                "v3_wrapper": v3,
                "code_to_number": code_to_number,
                "use_symmetry": use_symmetry,
                "plus_loss_weight": plus_loss_weight,
                "plus_l1_loss_weight": plus_l1_loss_weight,
                "raw_plus_loss_weight": raw_plus_loss_weight,
                "symmetry_loss_weight": symmetry_loss_weight,
                "pred_commit_loss_weight": pred_commit_loss_weight,
                "target_vq_ce_loss_weight": target_vq_ce_loss_weight,
                "target_vq_ce_temperature": target_vq_ce_temperature,
                "target_vq_ce_mode": target_vq_ce_mode,
                "target_vq_soft_temperature": target_vq_soft_temperature,
                "target_vq_soft_top_k": target_vq_soft_top_k,
                "projector_recon_loss_weight": projector_recon_loss_weight,
            }
            if train_input_mode == "fixed_v3_codes":
                train_eval = evaluate_fixed_codes(
                    fixed_codes=fixed_train_codes,
                    batch_size=int(config.get("eval_batch_size", config["batch_size"])),
                    **eval_kwargs,
                )
                eval_eval = evaluate_fixed_codes(
                    fixed_codes=fixed_eval_codes,
                    batch_size=int(config.get("eval_batch_size", config["batch_size"])),
                    **eval_kwargs,
                )
            else:
                train_eval = evaluate_loader(loader=train_eval_loader, **eval_kwargs)
                eval_eval = evaluate_loader(loader=eval_loader, **eval_kwargs)
            train_v3_recon_eval = {"v3_recon_loss": None}
            eval_v3_recon_eval = {"v3_recon_loss": None}
            train_v3_page_eval = None
            eval_v3_page_eval = None
            if train_input_mode == "image":
                train_v3_recon_eval = evaluate_v3_reconstruction(v3, train_eval_loader)
                eval_v3_recon_eval = evaluate_v3_reconstruction(v3, eval_loader)
            elif train_input_mode == "v3_page_sync":
                max_v3_eval_batches = int(config.get("v3_eval_max_batches", 0))
                train_v3_page_eval = evaluate_v3_page_loss(
                    v3,
                    v3_loss_fn,
                    train_v3_eval_loader,
                    max_batches=max_v3_eval_batches,
                )
                eval_v3_page_eval = evaluate_v3_page_loss(
                    v3,
                    v3_loss_fn,
                    eval_v3_page_loader,
                    max_batches=max_v3_eval_batches,
                )
                train_v3_recon_eval = {"v3_recon_loss": train_v3_page_eval["v3_recon_loss"]}
                eval_v3_recon_eval = {"v3_recon_loss": eval_v3_page_eval["v3_recon_loss"]}
            row = {
                "step": step,
                "optim_loss": float(loss.item()),
                "optim_plus_loss": float(plus_loss.item()),
                "optim_plus_l1_loss": float(plus_l1_loss.item()),
                "optim_pred_direction_loss": float(pred_direction_loss.item()),
                "optim_target_grad_mse_loss": float(target_grad_mse_loss.item()),
                "optim_target_grad_l1_loss": float(target_grad_l1_loss.item()),
                "optim_target_direction_loss": float(target_direction_loss.item()),
                "optim_target_grad_weight": effective_target_grad_weight,
                "optim_raw_plus_loss": float(raw_plus_loss.item()),
                "optim_target_vq_ce_loss": float(target_vq_ce_loss.item()),
                "optim_projector_recon_loss": float(projector_recon_loss.item()),
                "optim_symmetry_loss": float(symmetry_loss.item()),
                "optim_commit_loss": float(commit_loss.item()),
                "optim_v3_recon_loss": float(v3_recon_loss.item()),
                "optim_pred_codebook_update_enabled": float(pred_codebook_update_enabled),
                "optim_pred_codebook_ema_update_weight": (
                    0.0 if pred_codebook_ema_weight is None else float(pred_codebook_ema_weight)
                ),
                "optim_codebook_l2_from_init": codebook_l2_after_step,
                "optim_weighted_v3_loss": float(weighted_v3_loss.item()),
                "optim_weighted_addition_loss": float(weighted_addition_loss.item()),
                "optim_plus_grad_norm": optim_plus_grad_norm,
                "optim_v3_grad_norm": optim_v3_grad_norm,
                "train_v3_recon_loss": train_v3_recon_eval["v3_recon_loss"],
                "eval_v3_recon_loss": eval_v3_recon_eval["v3_recon_loss"],
            }
            row.update(flatten_v3_losses("optim", v3_losses))
            row.update(flatten_v3_eval_losses("train", train_v3_page_eval))
            row.update(flatten_v3_eval_losses("eval", eval_v3_page_eval))
            row.update(flatten_eval("train", train_eval))
            row.update(flatten_eval("eval", eval_eval))
            row.update(flatten_v3_diagnostics(v3_diag_payload))
            append_metrics(metrics_csv, metrics_jsonl, row)
            state = make_state(step, addition_model, optimizer, config, eval_eval, v3=v3)
            torch.save(state, run_dir / "latest.pt")
            topk.update(float(eval_eval["loss"]), step, state)
            write_visuals(
                run_dir=run_dir,
                metrics_csv=metrics_csv,
                train_eval=train_eval,
                eval_eval=eval_eval,
                addition_model=addition_model,
                v3_wrapper=v3,
                eval_loader=eval_loader,
                step=step,
                num_examples=int(config["vis_num_examples"]),
                sample_seed=int(config.get("vis_sample_seed", config["seed"])),
                triplet_grid_keep_last=int(config.get("triplet_grid_keep_last", 3)),
            )
            diag_text = ""
            if v3_diag_payload is not None:
                diag_summary = v3_diag_payload["summary"]
                diag_text = (
                    f" v3_o2o={diag_summary['one_to_one_score']:.4f}"
                    f" style_leak={diag_summary['content_style_leakage_over_chance']:.4f}"
                    f" codebook_l2={diag_summary['codebook_l2_from_init']:.4f}"
                )
            eval_v3_recon_text = (
                "nan"
                if eval_v3_recon_eval["v3_recon_loss"] is None
                else f"{eval_v3_recon_eval['v3_recon_loss']:.6f}"
            )
            codebook_l2_text = "nan" if codebook_l2_after_step is None else f"{codebook_l2_after_step:.4f}"
            print(
                f"step={step} loss={eval_eval['loss']:.6f} "
                f"v3_recon={v3_recon_loss.item():.6f} "
                f"eval_v3_recon={eval_v3_recon_text} "
                f"eval_num_acc={eval_eval['number_accuracy']:.4f} "
                f"eval_code_acc={eval_eval['code_accuracy']:.4f}"
                f" pred_cb_update={int(pred_codebook_update_enabled)}"
                f" cb_l2={codebook_l2_text}"
                f"{diag_text}"
            )
            if train_v3:
                v3.train()

    return run_dir


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--config", required=True)
    parser.add_argument("--max_steps", type=int, default=None)
    parser.add_argument("--batch_size", type=int, default=None)
    parser.add_argument("--eval_interval", type=int, default=None)
    parser.add_argument("--device", type=str, default=None)
    parser.add_argument("--run_name", type=str, default=None)
    parser.add_argument("--v3_config", type=str, default=None)
    parser.add_argument("--v3_checkpoint", type=str, default=None)
    parser.add_argument(
        "--operation_space",
        choices=("identity", "native_vq", "pca", "learned"),
        default=None,
    )
    parser.add_argument("--operation_dim", type=int, default=None)
    parser.add_argument("--learning_rate", type=float, default=None)
    parser.add_argument("--weight_decay", type=float, default=None)
    parser.add_argument("--plus_hidden_dim", type=int, default=None)
    parser.add_argument("--plus_hidden_layers", type=int, default=None)
    parser.add_argument("--train_input_mode", type=str, default=None)
    parser.add_argument("--train_ratio", type=float, default=None)
    parser.add_argument("--triplet_split_mode", type=str, default=None)
    parser.add_argument("--plus_loss_weight", type=float, default=None)
    parser.add_argument("--plus_l1_loss_weight", type=float, default=None)
    parser.add_argument("--raw_plus_loss_weight", type=float, default=None)
    parser.add_argument("--pred_commit_loss_weight", type=float, default=None)
    parser.add_argument("--save_top_k", type=int, default=None)
    parser.add_argument("--resume_checkpoint", type=str, default=None)
    parser.add_argument("--resume_optimizer", action="store_true")
    parser.add_argument("--train_v3", action="store_true", default=None)
    parser.add_argument("--v3_learning_rate", type=float, default=None)
    parser.add_argument("--v3_weight_decay", type=float, default=None)
    parser.add_argument("--v3_recon_loss_weight", type=float, default=None)
    parser.add_argument("--v3_loss_weight", type=float, default=None)
    parser.add_argument("--addition_triplets_per_page", type=int, default=None)
    parser.add_argument("--v3_diag_interval", type=int, default=None)
    parser.add_argument("--v3_diag_max_pages", type=int, default=None)
    parser.add_argument("--v3_eval_batch_size", type=int, default=None)
    parser.add_argument("--v3_eval_max_batches", type=int, default=None)
    parser.add_argument("--pred_codebook_update_start_step", type=int, default=None)
    parser.add_argument("--pred_codebook_update_interval", type=int, default=None)
    parser.add_argument("--pred_codebook_ema_update_weight", type=float, default=None)
    parser.add_argument("--pred_codebook_max_l2_from_init", type=float, default=None)
    parser.add_argument("--target_grad_weight", type=float, default=None)
    parser.add_argument("--target_grad_start_step", type=int, default=None)
    parser.add_argument("--target_grad_warmup_steps", type=int, default=None)
    args = parser.parse_args()

    config = load_yaml(args.config)
    config = apply_cli_overrides(config, args)
    run_dir = train(config)
    print(f"Run saved to {run_dir}")


if __name__ == "__main__":
    main()
