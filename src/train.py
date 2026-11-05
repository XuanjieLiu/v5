from __future__ import annotations

import argparse
import contextlib
import csv
import hashlib
import json
import math
import os
import random
from copy import deepcopy
from pathlib import Path
from typing import Dict, List

import numpy as np

# Required by deterministic CUDA matrix multiplications. It must be set before
# the first cuBLAS handle is created; exact-parity configs opt into enforcement.
os.environ.setdefault("CUBLAS_WORKSPACE_CONFIG", ":4096:8")

import torch
import torch.nn.functional as F
from torch import nn

from .data import (
    UppercasePageIndex,
    enumerate_int_triplets,
    iter_batches_forever,
    make_number_letter_map,
    normalize_content_symbols,
    make_canonical_table_loader,
    make_triplet_loader,
    make_v3_page_loader,
    save_split,
    split_triplets,
)
from .eval import (
    compare_code_majority_mappings,
    estimate_codebook_mapping,
    evaluate_canonical_arithmetic_table,
    evaluate_fixed_codes,
    evaluate_label_majority_code_arithmetic,
    evaluate_loader,
    evaluate_v3_reconstruction,
    label_majority_codes_from_mapping,
    majority_label_code_consistency_from_mapping,
)
from .plus_model import (
    AdditivePlusNet,
    AdditionModel,
    ContentPlusNet,
    IdentityProjector,
    FixedRandomCodebookProjector,
    LearnedProjector,
    NativeVQProjector,
    PCAProjector,
    scale_gradient,
    scheduled_target_grad_weight,
)
from .objectives import (
    compute_addition_objective,
    triplet_self_reconstruction_loss,
)
from .pipelines.catalog import (
    PAGE_TRAIN_MODES,
    TRAIN_INPUT_MODES,
    write_pipeline_snapshot,
)
from .pipelines.common import (
    forward_v3_page,
    sample_page_addition_batch,
)
from .v3_wrapper import FrozenV3, dump_yaml, load_yaml, prepend_sys_path, save_json
from .v3_diagnostics import compute_v3_content_diagnostics
from .visualize import (
    plot_loss_curves,
    plot_metrics,
    plot_v3_diagnostics,
    write_visuals,
)


PROJECT_ROOT = Path(__file__).resolve().parents[1]


def resolve_path(path_value: str | Path) -> Path:
    path = Path(path_value)
    if path.is_absolute():
        return path
    return (PROJECT_ROOT / path).resolve()


def resolve_v3_checkpoint(
    v3_config_value: str | Path, checkpoint_value: str | Path | None
) -> tuple[Path, Path]:
    v3_config_path = resolve_path(v3_config_value)
    if checkpoint_value is None:
        raise ValueError("v3_checkpoint is required unless v3_init_mode is 'random'.")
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


def sha256_file(path: str | Path) -> str:
    digest = hashlib.sha256()
    with Path(path).open("rb") as handle:
        for chunk in iter(lambda: handle.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def validate_addition_dataset_manifest(
    path: str | Path,
    *,
    content_symbols: str,
    triplets: list[tuple[int, int, int]],
    train_dir: Path,
    eval_dir: Path,
) -> dict:
    resolved_path = resolve_path(path)
    payload = json.loads(resolved_path.read_text(encoding="utf-8"))
    expected_triplets = [list(triplet) for triplet in triplets]
    checks = {
        "dataset": "HexAdditionV2",
        "version": 1,
        "operation": "ordered_single_hex_digit_addition_without_carry",
        "alphabet": content_symbols,
        "triplets": expected_triplets,
    }
    for key, expected in checks.items():
        if payload.get(key) != expected:
            raise ValueError(
                f"Addition manifest {resolved_path} has invalid {key}: "
                f"{payload.get(key)!r} != {expected!r}"
            )
    source_splits = payload.get("source_splits", {})
    if Path(source_splits.get("train", "")).resolve() != train_dir.resolve():
        raise ValueError("Addition manifest train source does not match letter_train_dir.")
    if Path(source_splits.get("eval", "")).resolve() != eval_dir.resolve():
        raise ValueError("Addition manifest eval source does not match letter_eval_dir.")
    source_manifest = Path(str(payload["source_manifest"])).resolve()
    if sha256_file(source_manifest) != payload.get("source_manifest_sha256"):
        raise ValueError("Addition manifest source dataset SHA256 no longer matches.")
    return {
        "path": str(resolved_path),
        "sha256": sha256_file(resolved_path),
        "source_manifest": str(source_manifest),
        "source_manifest_sha256": str(payload["source_manifest_sha256"]),
        "triplet_count": len(expected_triplets),
    }


def load_canonical_code_mapping(
    path: str | Path,
    *,
    n_codes: int,
    expected_v3_sha256: str | None = None,
) -> dict:
    resolved_path = resolve_path(path)
    payload = json.loads(resolved_path.read_text(encoding="utf-8"))
    label_to_code = {
        int(label): int(code) for label, code in payload["label_to_code"].items()
    }
    expected_labels = set(range(int(n_codes)))
    if set(label_to_code) != expected_labels:
        raise ValueError(
            "Canonical mapping must define every label exactly once: "
            f"expected {sorted(expected_labels)}, got {sorted(label_to_code)}."
        )
    if set(label_to_code.values()) != expected_labels:
        raise ValueError("Canonical mapping must be a bijection over all VQ codes.")
    source_sha = payload.get("source_v3_checkpoint_sha256")
    if expected_v3_sha256 and source_sha and source_sha != expected_v3_sha256:
        raise ValueError(
            "Canonical mapping V3 checkpoint SHA256 does not match the current V3."
        )
    payload["label_to_code"] = {
        str(label): code for label, code in sorted(label_to_code.items())
    }
    payload["resolved_path"] = str(resolved_path)
    return payload


def prepare_canonical_code_mapping(
    *,
    v3: FrozenV3,
    config: dict,
    run_dir: Path,
    v3_checkpoint_path: Path | None,
) -> dict | None:
    path_value = config.get("canonical_code_mapping_path")
    supervision_mode = str(config.get("addition_supervision_mode", "perceptual_vq"))
    if path_value is None and supervision_mode != "canonical_label_codes":
        return None
    if path_value is None:
        raise ValueError(
            "canonical_label_codes requires canonical_code_mapping_path."
        )
    mapping_path = resolve_path(path_value)
    checkpoint_sha = (
        None if v3_checkpoint_path is None else sha256_file(v3_checkpoint_path)
    )
    if not mapping_path.is_file():
        if not bool(config.get("canonical_mapping_auto_generate", False)):
            raise FileNotFoundError(
                f"Canonical code mapping does not exist: {mapping_path}"
            )
        mapping_path.parent.mkdir(parents=True, exist_ok=True)
        diagnostics = compute_v3_content_diagnostics(
            v3_wrapper=v3,
            letter_dir=resolve_path(
                config.get("canonical_mapping_dir", config["letter_train_dir"])
            ),
            batch_size=int(config.get("eval_batch_size", config["batch_size"])),
            fragment_len=int(config["fragment_len"]),
            max_pages=int(
                config.get("canonical_mapping_max_pages", config["mapping_max_pages"])
            ),
            number_min=0,
            number_max=len(str(config["content_symbols"])) - 1,
            number_to_letter=make_number_letter_map(
                0,
                len(str(config["content_symbols"])) - 1,
                content_symbols=str(config["content_symbols"]),
            ),
            content_symbols=str(config["content_symbols"]),
            step=0,
        )
        diagnostics.pop("_assignment_indices", None)
        assignment = diagnostics["hungarian_assignment"]
        if assignment is None:
            raise ValueError("Canonical bijective oracle training requires K == label count; overcomplete diagnostics use majority/purity")
        payload = {
            "schema_version": 1,
            "method": "hungarian_max_count_bijection",
            "source_v3_checkpoint": (
                None if v3_checkpoint_path is None else str(v3_checkpoint_path)
            ),
            "source_v3_checkpoint_sha256": checkpoint_sha,
            "source_letter_dir": str(
                resolve_path(
                    config.get("canonical_mapping_dir", config["letter_train_dir"])
                )
            ),
            "source_max_pages": int(
                config.get("canonical_mapping_max_pages", config["mapping_max_pages"])
            ),
            "label_to_code": assignment["label_to_code"],
            "code_to_label": assignment["code_to_label"],
            "matched_count": assignment["matched_count"],
            "total_count": assignment["total_count"],
            "assignment_accuracy": assignment["accuracy"],
            "confusion_code_by_label": diagnostics["confusion_code_by_label"],
        }
        save_json(payload, mapping_path)
    payload = load_canonical_code_mapping(
        mapping_path,
        n_codes=int(v3.model.vq.codebook.size(0)),
        expected_v3_sha256=checkpoint_sha,
    )
    save_json(
        {key: value for key, value in payload.items() if key != "resolved_path"},
        run_dir / "canonical_code_mapping.json",
    )
    config["resolved_canonical_code_mapping_path"] = str(mapping_path)
    config["resolved_canonical_code_mapping_sha256"] = sha256_file(mapping_path)
    return payload


def canonical_fixed_codes(
    *,
    triplets,
    label_to_code: dict,
    v3: FrozenV3,
) -> dict:
    numbers = torch.tensor(list(triplets), dtype=torch.long)
    normalized = {int(label): int(code) for label, code in label_to_code.items()}
    mapping = torch.tensor(
        [normalized[label] for label in range(len(normalized))], dtype=torch.long
    )
    target_indices = mapping[numbers]
    codebook = v3.model.vq.codebook.detach().float().cpu()
    return {
        "content_vq": codebook[target_indices],
        "target_indices": target_indices,
        "numbers": numbers,
    }


def module_max_abs_drift(module: nn.Module | None, reference: dict | None) -> float | None:
    if module is None or reference is None:
        return None
    current = module.state_dict()
    drift = 0.0
    for name, initial in reference.items():
        value = current[name].detach().cpu()
        if value.is_floating_point():
            drift = max(drift, float((value - initial).abs().max().item()))
        elif not torch.equal(value, initial):
            return float("inf")
    return drift


def update_canonical_gate_streak(
    metrics: dict | None,
    current_streak: int,
    *,
    required_accuracy: float,
    required_min_target_probability: float,
    required_streak: int,
) -> tuple[int, bool]:
    gate_ok = (
        metrics is not None
        and float(metrics["canonical_table_accuracy"]) >= float(required_accuracy)
        and float(metrics["canonical_table_min_target_probability"])
        >= float(required_min_target_probability)
    )
    streak = int(current_streak) + 1 if gate_ok else 0
    return streak, streak >= int(required_streak)


def apply_cli_overrides(config: dict, args: argparse.Namespace) -> dict:
    overrides = {
        "max_steps": args.max_steps,
        "batch_size": args.batch_size,
        "addition_batch_size": args.addition_batch_size,
        "eval_interval": args.eval_interval,
        "device": args.device,
        "run_name": args.run_name,
        "v3_config": args.v3_config,
        "v3_checkpoint": args.v3_checkpoint,
        "v3_init_mode": args.v3_init_mode,
        "operation_space": args.operation_space,
        "operation_dim": args.operation_dim,
        "learning_rate": args.learning_rate,
        "weight_decay": args.weight_decay,
        "plus_hidden_dim": args.plus_hidden_dim,
        "plus_hidden_layers": args.plus_hidden_layers,
        "addition_init_checkpoint": args.addition_init_checkpoint,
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
        "mapping_max_pages": args.mapping_max_pages,
        "v3_eval_batch_size": args.v3_eval_batch_size,
        "v3_eval_max_batches": args.v3_eval_max_batches,
        "pred_codebook_update_start_step": args.pred_codebook_update_start_step,
        "pred_codebook_update_interval": args.pred_codebook_update_interval,
        "pred_codebook_ema_update_weight": args.pred_codebook_ema_update_weight,
        "pred_codebook_max_l2_from_init": args.pred_codebook_max_l2_from_init,
        "target_grad_weight": args.target_grad_weight,
        "target_grad_start_step": args.target_grad_start_step,
        "target_grad_warmup_steps": args.target_grad_warmup_steps,
        "target_grad_mse_loss_weight": args.target_grad_mse_loss_weight,
        "target_grad_l1_loss_weight": args.target_grad_l1_loss_weight,
        "arithmetic_encoder_grad_scale": args.arithmetic_encoder_grad_scale,
        "arithmetic_encoder_grad_start_step": args.arithmetic_encoder_grad_start_step,
        "arithmetic_encoder_grad_warmup_steps": args.arithmetic_encoder_grad_warmup_steps,
        "arithmetic_encoder_max_grad_ratio": args.arithmetic_encoder_max_grad_ratio,
        "canonical_gate_required": args.canonical_gate_required,
    }
    for key, value in overrides.items():
        if value is not None:
            config[key] = value
    return config


def setup_seed(seed: int, deterministic_algorithms: bool = False) -> None:
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)
    # Match VVI's random-init training setup. Tiny nondeterministic convolution
    # differences can change early VQ assignments and then be amplified by EMA.
    torch.backends.cudnn.deterministic = True
    torch.backends.cudnn.benchmark = False
    torch.use_deterministic_algorithms(bool(deterministic_algorithms))


@contextlib.contextmanager
def preserve_torch_rng_state(enabled: bool = True):
    if not enabled:
        yield
        return
    cpu_state = torch.get_rng_state()
    cuda_states = torch.cuda.get_rng_state_all() if torch.cuda.is_available() else None
    try:
        yield
    finally:
        torch.set_rng_state(cpu_state)
        if cuda_states is not None:
            torch.cuda.set_rng_state_all(cuda_states)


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
            content_symbols=str(config["content_symbols"]),
        )
    save_json(mapping, run_dir / "v3_codebook_mapping.json")
    if step is not None:
        save_json(mapping, run_dir / f"v3_codebook_mapping_step_{step}.json")
    if was_training:
        v3.train()
    return mapping, code_mapping_to_number(mapping, number_to_letter)


def majority_mapping_can_change(config: dict, train_v3: bool) -> bool:
    """Return whether encoder or codebook state can invalidate a cached mapping."""
    return (
        bool(train_v3)
        or not bool(config.get("v3_freeze_codebook", not train_v3))
        or not bool(config.get("pred_freeze_codebook", True))
    )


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
    content_symbols: str,
) -> PCAProjector:
    page_index = UppercasePageIndex(
        letter_dir,
        fragment_len=fragment_len,
        content_symbols=content_symbols,
    )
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
    if operation_space == "fixed_random":
        if (bool(config.get("train_v3", False))
                or config.get("train_input_mode", "image") != "image"
                or config.get("prediction_mode", "content") != "content"
                or config.get("addition_supervision_mode", "perceptual_vq") != "perceptual_vq"
                or not bool(config.get("v3_freeze_codebook", True))
                or not bool(config.get("pred_freeze_codebook", True))):
            raise ValueError("fixed_random requires frozen perceptual image/content training.")
        if any(float(config.get(key, 0.0)) != 0 for key in (
            "projector_recon_loss_weight", "triplet_self_recon_loss_weight",
            "v3_recon_loss_weight", "target_vq_ce_loss_weight", "target_grad_weight",
        )):
            raise ValueError("fixed_random supports code-distance loss, not CE/reconstruction/joint loss.")
        if v3.native_vq_dim != content_dim:
            raise ValueError("fixed_random requires a source codebook in encoder content space.")
        if v3.random_codebook_projection is None:
            v3.random_codebook_projection = FixedRandomCodebookProjector(
                content_dim, op_dim, int(config.get("random_projection_seed", 0))
            ).to(v3.device)
        return v3.random_codebook_projection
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
            content_symbols=str(config["content_symbols"]),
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
        "Use identity, native_vq, fixed_random, pca, or learned."
    )


def build_addition_model(config: dict, v3: FrozenV3, device: torch.device):
    projector = build_projector(config, v3)
    config["resolved_operation_space"] = str(
        config.get("operation_space", "identity")
    )
    config["resolved_operation_dim"] = int(
        getattr(projector, "op_dim", config["content_dim"])
    )
    prediction_mode = str(config.get("prediction_mode", "content"))
    if prediction_mode not in {"content", "code_logits"}:
        raise ValueError("prediction_mode must be 'content' or 'code_logits'.")
    plus_operator = str(config.get("plus_operator", "mlp"))
    if plus_operator not in {"mlp", "additive"}:
        raise ValueError("plus_operator must be 'mlp' or 'additive'.")
    if plus_operator == "additive" and prediction_mode != "content":
        raise ValueError(
            "plus_operator='additive' currently requires prediction_mode='content'."
        )
    n_vq_codes = int(v3.model.vq.codebook.size(0))
    plus_output_dim = (
        n_vq_codes
        if prediction_mode == "code_logits"
        else int(config["resolved_operation_dim"])
    )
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
    model = AdditionModel(
        projector=projector,
        plus_net=plus_net,
        prediction_mode=prediction_mode,
    ).to(device)
    return model, prediction_mode, plus_operator


def initialize_addition_model(
    addition_model: nn.Module,
    checkpoint_path: str | Path,
    device: torch.device,
) -> dict:
    """Load only addition weights without inheriting run step or optimizer state."""
    resolved_path = resolve_path(checkpoint_path)
    checkpoint = torch.load(resolved_path, map_location=device)
    state_dict = checkpoint.get("addition_model")
    if state_dict is None:
        raise KeyError(
            f"Addition initialization checkpoint has no 'addition_model': {resolved_path}"
        )
    addition_model.load_state_dict(state_dict, strict=True)
    return {
        "path": str(resolved_path),
        "sha256": sha256_file(resolved_path),
        "source_step": int(checkpoint.get("step", 0)),
    }


def set_module_trainable(module: nn.Module, trainable: bool) -> None:
    module.train(bool(trainable))
    for parameter in module.parameters():
        parameter.requires_grad_(bool(trainable))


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


def make_state(
    step: int,
    addition_model,
    optimizer,
    config: dict,
    eval_metrics: dict,
    v3: FrozenV3 | None = None,
    scheduler=None,
) -> dict:
    state = {
        "step": step,
        "optimizer": optimizer.state_dict(),
        "config": config,
        "eval_metrics": {
            key: value
            for key, value in eval_metrics.items()
            if key not in {"heatmap", "heatmap_total", "confusion"}
        },
    }
    if addition_model is not None:
        state["addition_model"] = addition_model.state_dict()
        state["plus_model"] = addition_model.plus_net.state_dict()
    if v3 is not None and bool(config.get("train_v3", False)):
        state["v3_model"] = v3.model.state_dict()
    if scheduler is not None:
        state["scheduler"] = scheduler.state_dict()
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
    scheduler=None,
) -> int:
    checkpoint = torch.load(resolve_path(checkpoint_path), map_location=device)
    if addition_model is not None:
        addition_model.load_state_dict(checkpoint["addition_model"])
    if v3 is not None and load_v3 and "v3_model" in checkpoint:
        v3.model.load_state_dict(checkpoint["v3_model"], strict=False)
    if load_optimizer:
        optimizer.load_state_dict(checkpoint["optimizer"])
        if scheduler is not None and "scheduler" in checkpoint:
            scheduler.load_state_dict(checkpoint["scheduler"])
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


def grad_global_norm_for_loss(loss: torch.Tensor, parameters) -> float:
    params = [param for param in parameters if param.requires_grad]
    if not params or not loss.requires_grad:
        return 0.0
    gradients = torch.autograd.grad(
        loss,
        params,
        retain_graph=True,
        allow_unused=True,
    )
    total_sq = sum(
        float(grad.detach().float().pow(2).sum().item())
        for grad in gradients
        if grad is not None
    )
    return math.sqrt(total_sq)


def scheduled_arithmetic_encoder_scale(
    max_scale: float,
    step: int,
    *,
    start_step: int = 0,
    warmup_steps: int = 0,
) -> float:
    """Schedule only the gradient entering V3; plus-net gradients stay full."""
    max_scale = float(max_scale)
    if not 0.0 <= max_scale <= 1.0:
        raise ValueError("Arithmetic encoder gradient scale must be in [0, 1].")
    if int(step) <= int(start_step) or max_scale == 0.0:
        return 0.0
    if int(warmup_steps) <= 0:
        return max_scale
    progress = min((int(step) - int(start_step)) / float(warmup_steps), 1.0)
    return max_scale * progress


def gradient_ratio_limited_scale(
    *,
    scale_ceiling: float,
    v3_grad_norm: float,
    arithmetic_grad_norm: float,
    max_ratio: float,
) -> float:
    """Limit arithmetic encoder gradients relative to the current V3 gradient."""
    scale_ceiling = float(scale_ceiling)
    if scale_ceiling <= 0.0 or arithmetic_grad_norm <= 0.0:
        return 0.0
    if max_ratio <= 0.0:
        return scale_ceiling
    ratio_scale = float(max_ratio) * float(v3_grad_norm) / max(
        float(arithmetic_grad_norm), 1e-12
    )
    return min(scale_ceiling, max(ratio_scale, 0.0))


def backward_with_arithmetic_encoder_cap(
    *,
    optimizer,
    v3_loss: torch.Tensor,
    addition_loss: torch.Tensor,
    encoder_parameters,
    scale_ceiling: float,
    max_ratio: float,
    retain_v3_graph: bool = False,
) -> dict[str, float]:
    """Backprop both objectives while retaining full plus-net gradients.

    V3 gradients are saved first. The arithmetic objective is then backpropagated
    at full strength so addition-model gradients are untouched; only gradients on
    V3 encoder parameters are ratio-limited before the optimizer step.
    """
    encoder_params = [param for param in encoder_parameters if param.requires_grad]
    optimizer.zero_grad(set_to_none=True)
    v3_loss.backward(retain_graph=retain_v3_graph)
    v3_grads = {
        param: (None if param.grad is None else param.grad.detach().clone())
        for param in encoder_params
    }
    v3_grad_norm = math.sqrt(
        sum(
            float(grad.float().pow(2).sum().item())
            for grad in v3_grads.values()
            if grad is not None
        )
    )
    for param in encoder_params:
        param.grad = None

    addition_loss.backward()
    raw_arithmetic_grad_norm = grad_global_norm(encoder_params)
    effective_scale = gradient_ratio_limited_scale(
        scale_ceiling=scale_ceiling,
        v3_grad_norm=v3_grad_norm,
        arithmetic_grad_norm=raw_arithmetic_grad_norm,
        max_ratio=max_ratio,
    )
    for param in encoder_params:
        arithmetic_grad = param.grad
        v3_grad = v3_grads[param]
        if arithmetic_grad is None:
            param.grad = v3_grad
        elif v3_grad is None:
            param.grad = arithmetic_grad.mul(effective_scale)
        else:
            param.grad = v3_grad.add(arithmetic_grad, alpha=effective_scale)

    applied_arithmetic_grad_norm = raw_arithmetic_grad_norm * effective_scale
    return {
        "v3_encoder_grad_norm": v3_grad_norm,
        "raw_arithmetic_encoder_grad_norm": raw_arithmetic_grad_norm,
        "applied_arithmetic_encoder_grad_norm": applied_arithmetic_grad_norm,
        "effective_scale": effective_scale,
        "applied_ratio": applied_arithmetic_grad_norm / max(v3_grad_norm, 1e-12),
    }


@contextlib.contextmanager
def freeze_batchnorm_running_stats(module: nn.Module):
    states = []
    for child in module.modules():
        if isinstance(child, nn.modules.batchnorm._BatchNorm):
            states.append((child, child.training))
            child.eval()
    try:
        yield
    finally:
        for child, was_training in states:
            child.train(was_training)


def optimizer_group_lr(optimizer, name: str) -> float | None:
    for group in optimizer.param_groups:
        if group.get("name") == name:
            return float(group["lr"])
    return None


def build_v3_scheduler(optimizer, config: dict, steps_per_epoch: int):
    scheduler_name = str(config.get("v3_lr_scheduler", "none"))
    if scheduler_name == "none":
        return None
    if scheduler_name != "exponential_decay":
        raise ValueError("v3_lr_scheduler must be 'none' or 'exponential_decay'.")
    if int(steps_per_epoch) <= 0:
        raise ValueError("steps_per_epoch must be positive for V3 scheduling.")

    decay_factor = float(config.get("v3_lr_decay_factor", 0.98))
    decay_epochs = float(config.get("v3_lr_decay_epochs", 20))
    min_factor = float(config.get("v3_lr_decay_min_factor", 0.02))
    warmup_epochs = int(config.get("v3_lr_warmup_epochs", 0))
    warmup_factor = float(config.get("v3_lr_warmup_factor", 0.1))

    def v3_factor(epoch: int) -> float:
        if epoch < warmup_epochs:
            return warmup_factor
        return max(
            min_factor,
            decay_factor ** ((epoch - warmup_epochs) / decay_epochs),
        )

    lr_lambdas = [
        (v3_factor if group.get("name") == "v3" else (lambda _epoch: 1.0))
        for group in optimizer.param_groups
    ]
    return torch.optim.lr_scheduler.LambdaLR(optimizer, lr_lambda=lr_lambdas)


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
    "v3_diag_oracle_one_to_one_accuracy",
    "v3_diag_macro_atom_purity",
    "v3_diag_codebook_purity",
    "v3_diag_active_codes",
    "v3_diag_usage_perplexity",
    "v3_diag_dominant_label_coverage",
    "v3_diag_assignment_agreement",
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
            "v3_diag_oracle_one_to_one_accuracy": summary.get("oracle_one_to_one_accuracy"),
            "v3_diag_macro_atom_purity": summary.get("macro_atom_purity"),
            "v3_diag_codebook_purity": summary.get("codebook_purity"),
            "v3_diag_active_codes": summary.get("active_codes"),
            "v3_diag_usage_perplexity": summary.get("usage_perplexity"),
            "v3_diag_dominant_label_coverage": summary.get("dominant_label_coverage"),
            "v3_diag_assignment_agreement": summary.get("assignment_agreement"),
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
    "v3_structure_loss",
    "v3_content_loss",
    "v3_style_loss",
    "v3_sample_loss",
    "v3_fragment_loss",
    "v3_cross_batch_loss",
    "v3_cross_frag_loss",
    "v3_commit_loss",
    "v3_rank_loss",
    "v3_weighted_rank_loss",
    "v3_rank_effective_rank",
]


def build_v3_loss(v3: FrozenV3, *, include_rank: bool = True):
    with prepend_sys_path(v3.v3_root):
        from model.v3_loss import V3Loss

    loss_config = deepcopy(v3.config["loss_config"])
    if not include_rank and "rank_regularization" in loss_config:
        loss_config["rank_regularization"]["enabled"] = False
    return V3Loss(loss_config)


def flatten_v3_losses(prefix: str, losses: dict | None) -> dict:
    row = {f"{prefix}_{key}": None for key in V3_LOSS_METRIC_KEYS}
    if losses is None:
        return row
    aliases = {
        "v3_total_loss": ("total_loss",),
        "v3_recon_loss": ("recon_loss",),
        "v3_structure_loss": ("v3_loss",),
        "v3_content_loss": ("content_loss",),
        "v3_style_loss": ("style_loss",),
        "v3_sample_loss": ("sample_loss", "cross_batch_loss"),
        "v3_fragment_loss": ("fragment_loss", "cross_frag_loss"),
        "v3_cross_batch_loss": ("cross_batch_loss",),
        "v3_cross_frag_loss": ("cross_frag_loss",),
        "v3_commit_loss": ("commit_loss",),
        "v3_rank_loss": ("rank_loss",),
        "v3_weighted_rank_loss": ("weighted_rank_loss",),
        "v3_rank_effective_rank": ("rank_effective_rank",),
    }
    for metric_key, loss_keys in aliases.items():
        value = next(
            (losses[key] for key in loss_keys if losses.get(key) is not None),
            None,
        )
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


def empty_addition_eval() -> dict:
    heatmap = np.full((21, 21), np.nan, dtype=np.float32)
    zeros = np.zeros((21, 21), dtype=np.float32)
    return {
        "loss": 0.0,
        "plus_loss": 0.0,
        "plus_l1_loss": 0.0,
        "raw_plus_loss": 0.0,
        "target_vq_ce_loss": 0.0,
        "projector_recon_loss": 0.0,
        "triplet_self_recon_loss": 0.0,
        "symmetry_loss": 0.0,
        "commit_loss": 0.0,
        "code_accuracy": 0.0,
        "number_accuracy": 0.0,
        "fixed_number_accuracy": 0.0,
        "count": 0,
        "heatmap": heatmap,
        "heatmap_total": zeros,
        "confusion": zeros.copy(),
    }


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
        losses = forward_v3_page(
            v3, images, v3_loss_fn, freeze_codebook=True
        ).losses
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
    param_groups = []
    v3_group = None
    if bool(config.get("train_v3", False)):
        v3_params = [param for param in v3.model.parameters() if param.requires_grad]
        if not v3_params:
            raise ValueError("train_v3=true but no V3 parameters are trainable.")
        v3_group = {
            "name": "v3",
            "params": v3_params,
            "lr": float(config.get("v3_learning_rate", config["learning_rate"])),
            "weight_decay": float(config.get("v3_weight_decay", config["weight_decay"])),
        }
    addition_group = None
    if addition_model is not None:
        addition_params = [
            param for param in addition_model.parameters() if param.requires_grad
        ]
        if addition_params:
            addition_group = {
                "name": "addition",
                "params": addition_params,
                "lr": float(config["learning_rate"]),
                "weight_decay": float(config["weight_decay"]),
            }
    group_order = (
        (v3_group, addition_group)
        if bool(config.get("v3_optimizer_group_first", False))
        else (addition_group, v3_group)
    )
    param_groups.extend(group for group in group_order if group is not None)
    if not param_groups:
        raise ValueError("No trainable parameters were provided to the optimizer.")
    return torch.optim.AdamW(param_groups)


class TopKCheckpoints:
    def __init__(self, run_dir: Path, k: int, metric_key: str = "loss"):
        self.run_dir = run_dir
        self.k = int(k)
        self.metric_key = str(metric_key)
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
            if self.metric_key not in eval_metrics:
                continue
            self.records.append(
                (
                    float(eval_metrics[self.metric_key]),
                    int(state.get("step", 0)),
                    state,
                )
            )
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
    fieldnames = list(row.keys())
    if metrics_csv.exists():
        with metrics_csv.open(newline="", encoding="utf-8") as f:
            reader = csv.DictReader(f)
            existing_fieldnames = list(reader.fieldnames or [])
            existing_rows = list(reader)
        new_fields = [key for key in fieldnames if key not in existing_fieldnames]
        if new_fields:
            fieldnames = [*existing_fieldnames, *new_fields]
            temp_path = metrics_csv.with_suffix(metrics_csv.suffix + ".tmp")
            with temp_path.open("w", newline="", encoding="utf-8") as f:
                writer = csv.DictWriter(f, fieldnames=fieldnames)
                writer.writeheader()
                writer.writerows(existing_rows)
            temp_path.replace(metrics_csv)
        else:
            fieldnames = existing_fieldnames
    with metrics_csv.open("a", newline="", encoding="utf-8") as f:
        writer = csv.DictWriter(f, fieldnames=fieldnames)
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
        f"{prefix}_triplet_self_recon_loss": payload.get(
            "triplet_self_recon_loss", 0.0
        ),
        f"{prefix}_symmetry_loss": payload["symmetry_loss"],
        f"{prefix}_commit_loss": payload["commit_loss"],
        f"{prefix}_code_accuracy": payload["code_accuracy"],
        f"{prefix}_number_accuracy": payload["number_accuracy"],
        f"{prefix}_fixed_number_accuracy": payload.get(
            "fixed_number_accuracy", payload["number_accuracy"]
        ),
        f"{prefix}_count": payload["count"],
        f"{prefix}_evaluated_pair_count": payload.get("evaluated_pair_count"),
        f"{prefix}_pair_sample_count_min": payload.get("pair_sample_count_min"),
        f"{prefix}_pair_sample_count_max": payload.get("pair_sample_count_max"),
    }


def flatten_label_majority_code_eval(prefix: str, payload: dict | None) -> dict:
    keys = (
        "label_majority_code_accuracy",
        "label_majority_code_correct_count",
        "label_majority_code_count",
        "label_majority_code_mapped_count",
        "label_majority_code_missing_mapping_count",
    )
    return {
        f"{prefix}_{key}": None if payload is None else payload[key]
        for key in keys
    }


def train(config: dict) -> Path:
    setup_seed(
        int(config["seed"]),
        deterministic_algorithms=bool(config.get("deterministic_algorithms", False)),
    )
    device = choose_device(str(config.get("device", "cuda")))
    run_dir = resolve_path(config["output_root"]) / str(config["run_name"])
    run_dir.mkdir(parents=True, exist_ok=True)
    metrics_csv = run_dir / "metrics.csv"
    metrics_jsonl = run_dir / "metrics.jsonl"

    config = dict(config)
    content_symbols = normalize_content_symbols(config.get("content_symbols"))
    config["content_symbols"] = content_symbols
    config["resolved_content_symbol_count"] = len(content_symbols)
    config.setdefault("triplet_self_recon_loss_weight", 0.0)
    config.setdefault("eval_image_triplets_per_pair", 1)
    config.setdefault("vis_interval", 2000)
    if int(config["vis_interval"]) < 0:
        raise ValueError("vis_interval must be non-negative.")
    triplet_self_recon_loss_weight = float(
        config["triplet_self_recon_loss_weight"]
    )
    if triplet_self_recon_loss_weight < 0.0:
        raise ValueError("triplet_self_recon_loss_weight must be non-negative.")
    eval_image_triplets_per_pair = int(config["eval_image_triplets_per_pair"])
    if eval_image_triplets_per_pair <= 0:
        raise ValueError("eval_image_triplets_per_pair must be positive.")
    config["resolved_run_dir"] = str(run_dir)
    dump_yaml(config, run_dir / "config.yaml")

    number_to_letter = make_number_letter_map(
        int(config["number_min"]),
        int(config["number_max"]),
        content_symbols=content_symbols,
    )
    save_json({str(k): v for k, v in number_to_letter.items()}, run_dir / "number_letter_map.json")
    addition_supervision_mode = str(
        config.get("addition_supervision_mode", "perceptual_vq")
    )
    if addition_supervision_mode not in {
        "perceptual_vq",
        "canonical_label_codes",
    }:
        raise ValueError(
            "addition_supervision_mode must be 'perceptual_vq' or "
            "'canonical_label_codes'."
        )

    triplets = enumerate_int_triplets(int(config["number_min"]), int(config["number_max"]))
    addition_manifest_path = config.get("addition_dataset_manifest")
    if addition_manifest_path:
        addition_manifest = validate_addition_dataset_manifest(
            addition_manifest_path,
            content_symbols=content_symbols,
            triplets=triplets,
            train_dir=resolve_path(config["letter_train_dir"]),
            eval_dir=resolve_path(config["letter_eval_dir"]),
        )
        config["resolved_addition_dataset_manifest"] = addition_manifest["path"]
        config["resolved_addition_dataset_manifest_sha256"] = addition_manifest["sha256"]
        config["resolved_source_dataset_manifest"] = addition_manifest["source_manifest"]
        config["resolved_source_dataset_manifest_sha256"] = addition_manifest[
            "source_manifest_sha256"
        ]
        dump_yaml(config, run_dir / "config.yaml")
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
    train_triplet_drop_last = bool(config.get("train_triplet_drop_last", False))
    if train_triplet_drop_last and train_input_mode not in {
        "image", "v3_page_plus_triplet"
    }:
        raise ValueError(
            "train_triplet_drop_last requires image or v3_page_plus_triplet mode."
        )
    page_train_modes = PAGE_TRAIN_MODES
    addition_enabled = train_input_mode != "v3_page_only"
    if train_input_mode not in TRAIN_INPUT_MODES:
        raise ValueError(
            "train_input_mode must be 'image', 'fixed_v3_codes', "
            "'v3_page_only', 'v3_page_sync', or 'v3_page_plus_triplet'."
        )
    if triplet_self_recon_loss_weight > 0.0:
        if train_input_mode != "v3_page_plus_triplet":
            raise ValueError(
                "triplet_self_recon_loss_weight > 0 requires "
                "train_input_mode: v3_page_plus_triplet."
            )
        if not bool(config.get("train_v3", False)):
            raise ValueError(
                "triplet_self_recon_loss_weight > 0 requires train_v3: true."
            )
    if addition_supervision_mode == "canonical_label_codes":
        if bool(config.get("train_v3", False)):
            raise ValueError(
                "canonical_label_codes is an oracle-teacher mode and cannot be "
                "combined with train_v3: true."
            )
        if train_input_mode != "fixed_v3_codes":
            raise ValueError(
                "canonical_label_codes requires train_input_mode: fixed_v3_codes."
            )
    page_record_order = str(config.get("v3_page_record_order", "sorted"))
    loader_rng_mode = str(config.get("loader_rng_mode", "legacy_shared"))
    if loader_rng_mode not in {"legacy_shared", "isolated", "vvi_exact"}:
        raise ValueError(
            "loader_rng_mode must be 'legacy_shared', 'isolated', or 'vvi_exact'."
        )
    v3_stream_generator = (
        torch.Generator() if loader_rng_mode == "isolated" else None
    )
    addition_train_generator = (
        None
        if loader_rng_mode == "legacy_shared"
        else torch.Generator().manual_seed(int(config["seed"]) + 50000)
    )
    addition_eval_generator = (
        None
        if loader_rng_mode == "legacy_shared"
        else torch.Generator().manual_seed(int(config["seed"]) + 60000)
    )
    diagnostic_generator = (
        None
        if loader_rng_mode == "legacy_shared"
        else torch.Generator().manual_seed(int(config["seed"]) + 70000)
    )
    vvi_exact_workers = loader_rng_mode == "vvi_exact"
    addition_train_loader = None
    if train_input_mode in page_train_modes:
        train_loader = make_v3_page_loader(
            letter_dir=resolve_path(config["letter_train_dir"]),
            batch_size=int(config["batch_size"]),
            fragment_len=int(config["fragment_len"]),
            n_fragments=int(config.get("v3_n_fragments", len(content_symbols))),
            deterministic=False,
            sample_seed=int(config["seed"]),
            shuffle=True,
            num_workers=int(config["num_workers"]),
            pin_memory=pin_memory,
            prefetch_factor=dataloader_prefetch_factor,
            record_order=page_record_order,
            generator=v3_stream_generator,
            persistent_workers=False if vvi_exact_workers else None,
            content_symbols=content_symbols,
        )
        if train_input_mode == "v3_page_plus_triplet":
            addition_train_loader = make_triplet_loader(
                triplets=train_triplets,
                letter_dir=resolve_path(config["letter_train_dir"]),
                number_to_letter=number_to_letter,
                batch_size=int(config.get("addition_batch_size", 128)),
                fragment_len=int(config["fragment_len"]),
                deterministic=False,
                sample_seed=int(config["seed"]) + 50000,
                shuffle=True,
                drop_last=train_triplet_drop_last,
                num_workers=int(config["num_workers"]),
                pin_memory=pin_memory,
                prefetch_factor=dataloader_prefetch_factor,
                generator=addition_train_generator,
                persistent_workers=False if vvi_exact_workers else None,
                content_symbols=content_symbols,
            )
    else:
        if addition_supervision_mode == "canonical_label_codes":
            train_loader = make_canonical_table_loader(
                triplets=train_triplets,
                batch_size=int(config["batch_size"]),
                shuffle=True,
                generator=addition_train_generator,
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
                drop_last=train_triplet_drop_last,
                num_workers=int(config["num_workers"]),
                pin_memory=pin_memory,
                prefetch_factor=dataloader_prefetch_factor,
                generator=addition_train_generator,
                persistent_workers=False if vvi_exact_workers else None,
                content_symbols=content_symbols,
            )
    train_eval_loader = None
    if addition_enabled:
        if addition_supervision_mode == "canonical_label_codes":
            train_eval_loader = make_canonical_table_loader(
                triplets=train_triplets,
                batch_size=int(config.get("eval_batch_size", config["batch_size"])),
                shuffle=False,
                generator=addition_eval_generator,
            )
        else:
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
                generator=addition_eval_generator,
                samples_per_triplet=eval_image_triplets_per_pair,
                content_symbols=content_symbols,
            )
    train_v3_eval_loader = None
    eval_v3_page_loader = None
    if train_input_mode in page_train_modes:
        if bool(config.get("train_v3_page_eval", True)):
            train_v3_eval_loader = make_v3_page_loader(
                letter_dir=resolve_path(config["letter_train_dir"]),
                batch_size=int(config.get("v3_eval_batch_size", config["batch_size"])),
                fragment_len=int(config["fragment_len"]),
                n_fragments=int(config.get("v3_n_fragments", len(content_symbols))),
                deterministic=True,
                sample_seed=int(config["seed"]) + 30000,
                shuffle=False,
                num_workers=0,
                pin_memory=pin_memory,
                record_order=page_record_order,
                generator=diagnostic_generator,
                content_symbols=content_symbols,
            )
        eval_v3_page_loader = make_v3_page_loader(
            letter_dir=resolve_path(config.get("letter_val_dir", config["letter_eval_dir"])),
            batch_size=int(config.get("v3_eval_batch_size", config["batch_size"])),
            fragment_len=int(config["fragment_len"]),
            n_fragments=int(config.get("v3_n_fragments", len(content_symbols))),
            deterministic=True,
            sample_seed=int(config["seed"]) + 40000,
            shuffle=False,
            num_workers=0,
            pin_memory=pin_memory,
            record_order=page_record_order,
            generator=(
                None if loader_rng_mode == "vvi_exact" else diagnostic_generator
            ),
            persistent_workers=False if vvi_exact_workers else None,
            content_symbols=content_symbols,
        )
    eval_loader = None
    if addition_enabled:
        if addition_supervision_mode == "canonical_label_codes":
            eval_loader = make_canonical_table_loader(
                triplets=eval_triplets,
                batch_size=int(config.get("eval_batch_size", config["batch_size"])),
                shuffle=False,
                generator=addition_eval_generator,
            )
        else:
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
                generator=addition_eval_generator,
                samples_per_triplet=eval_image_triplets_per_pair,
                content_symbols=content_symbols,
            )

    train_v3 = bool(config.get("train_v3", False))
    v3_init_mode = str(config.get("v3_init_mode", "checkpoint"))
    if v3_init_mode not in {"checkpoint", "random"}:
        raise ValueError("v3_init_mode must be 'checkpoint' or 'random'.")
    v3_config_path = resolve_path(config["v3_config"])
    v3_checkpoint_path = None
    if v3_init_mode == "checkpoint":
        v3_config_path, v3_checkpoint_path = resolve_v3_checkpoint(
            config["v3_config"], config.get("v3_checkpoint")
        )
    elif not train_v3:
        raise ValueError("v3_init_mode='random' requires train_v3: true.")
    config["resolved_v3_config"] = str(v3_config_path)
    config["resolved_v3_checkpoint"] = (
        None if v3_checkpoint_path is None else str(v3_checkpoint_path)
    )
    config["resolved_v3_init_mode"] = v3_init_mode
    dump_yaml(config, run_dir / "config.yaml")
    v3 = FrozenV3(
        v3_root=resolve_path(config["v3_root"]),
        v3_config_path=v3_config_path,
        v3_checkpoint_path=v3_checkpoint_path,
        device=device,
        trainable=train_v3,
        freeze_codebook=bool(config.get("v3_freeze_codebook", not train_v3)),
    )
    if loader_rng_mode == "vvi_exact" and page_record_order != "filesystem":
        raise ValueError(
            "loader_rng_mode='vvi_exact' requires "
            "v3_page_record_order='filesystem'."
        )
    if v3_stream_generator is not None:
        v3_stream_generator.manual_seed(int(config["seed"]) + 40000)
    if int(config["content_dim"]) != v3.content_dim:
        raise ValueError(f"content_dim={config['content_dim']} does not match V3 d_emb_c={v3.content_dim}.")
    if config.get("operation_space") == "fixed_random":
        # Mapping diagnostics must use projected nearest neighbors from the start.
        build_projector(config, v3)
    if train_v3 and train_input_mode not in page_train_modes:
        raise ValueError(
            "train_v3=true requires train_input_mode='v3_page_only', "
            "'v3_page_sync', or 'v3_page_plus_triplet' to preserve V3's "
            "same-style page loss."
        )

    canonical_mapping = prepare_canonical_code_mapping(
        v3=v3,
        config=config,
        run_dir=run_dir,
        v3_checkpoint_path=v3_checkpoint_path,
    )
    canonical_label_to_code = (
        None
        if canonical_mapping is None
        else {
            int(label): int(code)
            for label, code in canonical_mapping["label_to_code"].items()
        }
    )

    initial_v3_codebook = None
    if train_v3:
        initial_v3_codebook = v3.model.vq.codebook.detach().float().cpu().clone()
    v3_loss_fn = build_v3_loss(v3) if train_input_mode in page_train_modes else None

    if v3_init_mode == "random":
        mapping = {"code_to_letter": {}, "code_to_label": {}, "counts": {}}
        code_to_number = {}
    else:
        mapping, code_to_number = refresh_codebook_mapping(
            v3, config, run_dir, number_to_letter
        )
    fixed_mapping = deepcopy(mapping)
    fixed_code_to_number = dict(code_to_number)
    save_json(fixed_mapping, run_dir / "v3_codebook_mapping_initial.json")
    mapping_mutable = majority_mapping_can_change(config, train_v3)
    config["resolved_majority_mapping_mutable"] = mapping_mutable
    if addition_supervision_mode == "canonical_label_codes":
        code_to_number = {
            int(code): int(label)
            for label, code in canonical_label_to_code.items()
            if int(label) <= int(config["number_max"])
        }
        fixed_code_to_number = dict(code_to_number)

    addition_model = None
    prediction_mode = str(config.get("prediction_mode", "content"))
    plus_operator = str(config.get("plus_operator", "mlp"))
    if addition_enabled:
        with preserve_torch_rng_state(loader_rng_mode == "vvi_exact"):
            addition_model, prediction_mode, plus_operator = build_addition_model(
                config, v3, device
            )
        addition_init_checkpoint = config.get("addition_init_checkpoint")
        if addition_init_checkpoint:
            init_metadata = initialize_addition_model(
                addition_model,
                addition_init_checkpoint,
                device,
            )
            config["resolved_addition_init_checkpoint"] = init_metadata["path"]
            config["resolved_addition_init_checkpoint_sha256"] = init_metadata["sha256"]
            config["resolved_addition_init_source_step"] = init_metadata["source_step"]
            if config.get("operation_space") == "fixed_random":
                mapping, code_to_number = refresh_codebook_mapping(v3, config, run_dir, number_to_letter)
                fixed_mapping, fixed_code_to_number = deepcopy(mapping), dict(code_to_number)
                save_json(fixed_mapping, run_dir / "v3_codebook_mapping_initial.json")
        train_addition_model = bool(config.get("train_addition_model", True))
        if not train_addition_model and not addition_init_checkpoint:
            raise ValueError(
                "train_addition_model=false requires addition_init_checkpoint."
            )
        set_module_trainable(addition_model, train_addition_model)
        if (
            addition_supervision_mode == "canonical_label_codes"
            and prediction_mode != "code_logits"
        ):
            raise ValueError(
                "canonical_label_codes requires prediction_mode: code_logits."
            )
    else:
        config["resolved_operation_space"] = "none"
        config["resolved_operation_dim"] = 0
        prediction_mode = "none"
        plus_operator = "none"
    config["resolved_prediction_mode"] = prediction_mode
    config["resolved_plus_operator"] = plus_operator
    initial_addition_state = (
        None
        if addition_model is None
        else {
            name: value.detach().cpu().clone()
            for name, value in addition_model.state_dict().items()
        }
    )
    dump_yaml(config, run_dir / "config.yaml")
    write_pipeline_snapshot(config, run_dir, "train")
    optimizer = build_optimizer(addition_model, v3, config)
    steps_per_epoch = len(train_loader) if train_input_mode in page_train_modes else 0
    config["resolved_steps_per_epoch"] = int(steps_per_epoch)
    scheduler = build_v3_scheduler(optimizer, config, steps_per_epoch)
    dump_yaml(config, run_dir / "config.yaml")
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
            scheduler=scheduler,
        )
        if not bool(config.get("resume_optimizer", False)):
            set_optimizer_learning_rate(
                optimizer,
                float(config["learning_rate"]),
                float(config.get("v3_learning_rate", config["learning_rate"])),
            )
        config["resolved_resume_step"] = start_step
        if config.get("operation_space") == "fixed_random":
            mapping, code_to_number = refresh_codebook_mapping(v3, config, run_dir, number_to_letter)
            fixed_mapping, fixed_code_to_number = deepcopy(mapping), dict(code_to_number)
            save_json(fixed_mapping, run_dir / "v3_codebook_mapping_initial.json")
        dump_yaml(config, run_dir / "config.yaml")
        if start_step >= int(config["max_steps"]):
            raise ValueError(f"resume step {start_step} must be below max_steps={config['max_steps']}.")
    checkpoint_metric = str(config.get("checkpoint_selection_metric", "loss"))
    topk = TopKCheckpoints(
        run_dir=run_dir,
        k=int(config["save_top_k"]),
        metric_key=checkpoint_metric,
    )
    train_iter = iter_batches_forever(train_loader)
    addition_train_iter = (
        None
        if addition_train_loader is None
        else iter_batches_forever(addition_train_loader)
    )
    fixed_train_codes = None
    fixed_eval_codes = None
    if train_input_mode == "fixed_v3_codes":
        if addition_supervision_mode == "canonical_label_codes":
            fixed_train_codes = canonical_fixed_codes(
                triplets=train_triplets,
                label_to_code=canonical_label_to_code,
                v3=v3,
            )
            fixed_eval_codes = canonical_fixed_codes(
                triplets=eval_triplets,
                label_to_code=canonical_label_to_code,
                v3=v3,
            )
        else:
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
    target_grad_mse_loss_weight = config.get("target_grad_mse_loss_weight")
    target_grad_l1_loss_weight = config.get("target_grad_l1_loss_weight")
    arithmetic_encoder_grad_scale = float(
        config.get("arithmetic_encoder_grad_scale", 1.0)
    )
    if not 0.0 <= arithmetic_encoder_grad_scale <= 1.0:
        raise ValueError("arithmetic_encoder_grad_scale must be in [0, 1].")
    arithmetic_encoder_grad_start_step = int(
        config.get("arithmetic_encoder_grad_start_step", 0)
    )
    arithmetic_encoder_grad_warmup_steps = int(
        config.get("arithmetic_encoder_grad_warmup_steps", 0)
    )
    arithmetic_encoder_max_grad_ratio = float(
        config.get("arithmetic_encoder_max_grad_ratio", 0.0)
    )
    if arithmetic_encoder_grad_start_step < 0 or arithmetic_encoder_grad_warmup_steps < 0:
        raise ValueError("Arithmetic encoder schedule steps must be non-negative.")
    if arithmetic_encoder_max_grad_ratio < 0:
        raise ValueError("arithmetic_encoder_max_grad_ratio must be non-negative.")
    ratio_capped_arithmetic = arithmetic_encoder_max_grad_ratio > 0.0
    if ratio_capped_arithmetic and train_input_mode != "v3_page_plus_triplet":
        raise ValueError(
            "arithmetic_encoder_max_grad_ratio currently requires "
            "train_input_mode='v3_page_plus_triplet'."
        )
    if target_grad_mse_loss_weight is not None:
        target_grad_mse_loss_weight = float(target_grad_mse_loss_weight)
    if target_grad_l1_loss_weight is not None:
        target_grad_l1_loss_weight = float(target_grad_l1_loss_weight)
    resolved_target_grad_mse_loss_weight = (
        plus_loss_weight
        if target_grad_mse_loss_weight is None
        else target_grad_mse_loss_weight
    )
    resolved_target_grad_l1_loss_weight = (
        plus_l1_loss_weight
        if target_grad_l1_loss_weight is None
        else target_grad_l1_loss_weight
    )
    if target_grad_weight < 0:
        raise ValueError("target_grad_weight must be non-negative.")
    if target_grad_start_step < 0 or target_grad_warmup_steps < 0:
        raise ValueError("target-gradient schedule steps must be non-negative.")
    if target_grad_weight > 0 and not train_v3:
        raise ValueError("target_grad_weight > 0 requires train_v3: true.")
    if target_grad_weight > 0 and train_input_mode == "fixed_v3_codes":
        raise ValueError("target gradients require image-backed V3 codes, not fixed_v3_codes.")
    if train_input_mode == "v3_page_plus_triplet":
        if prediction_mode != "code_logits":
            raise ValueError(
                "v3_page_plus_triplet currently requires prediction_mode='code_logits'."
            )
        if not bool(config.get("pred_freeze_codebook", True)):
            raise ValueError(
                "v3_page_plus_triplet requires pred_freeze_codebook: true; "
                "only the V3 page stream may update the codebook."
            )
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
    canonical_gate_required = bool(config.get("canonical_gate_required", False))
    canonical_gate_accuracy = float(config.get("canonical_gate_accuracy", 1.0))
    canonical_gate_min_target_probability = float(
        config.get("canonical_gate_min_target_probability", 0.99)
    )
    canonical_gate_patience = int(config.get("canonical_gate_patience", 5))
    if canonical_gate_required and addition_supervision_mode != "canonical_label_codes":
        raise ValueError(
            "canonical_gate_required is only valid for canonical_label_codes."
        )
    if canonical_gate_patience <= 0:
        raise ValueError("canonical_gate_patience must be positive.")
    canonical_gate_streak = 0
    canonical_gate_passed = False
    assignment_reference_path = run_dir / "v3_assignment_reference.json"
    v3_assignment_reference = None
    if assignment_reference_path.is_file():
        v3_assignment_reference = torch.tensor(
            json.loads(assignment_reference_path.read_text(encoding="utf-8")),
            dtype=torch.long,
        )
    if (
        train_v3
        and bool(config.get("record_v3_baseline", False))
        and v3_assignment_reference is None
    ):
        baseline_payload = compute_v3_content_diagnostics(
            v3_wrapper=v3,
            letter_dir=resolve_path(
                config.get("v3_diag_dir", config["letter_eval_dir"])
            ),
            batch_size=int(config.get("eval_batch_size", config["batch_size"])),
            fragment_len=int(config["fragment_len"]),
            max_pages=v3_diag_max_pages,
            number_min=int(config.get("v3_diag_number_min", 0)),
            number_max=int(config.get("v3_diag_number_max", len(content_symbols) - 1)),
            number_to_letter=number_to_letter,
            content_symbols=content_symbols,
            initial_codebook=initial_v3_codebook,
            reference_assignments=None,
            step=0,
        )
        v3_assignment_reference = baseline_payload.pop("_assignment_indices")
        v3_assignment_reference = v3_assignment_reference.detach().cpu().clone()
        baseline_payload["summary"]["assignment_agreement"] = 1.0
        assignment_reference_path.write_text(
            json.dumps(v3_assignment_reference.tolist()),
            encoding="utf-8",
        )
        save_json(baseline_payload, run_dir / "v3_diagnostics_step_0.json")
        save_json(baseline_payload, run_dir / "v3_diagnostics_latest.json")

    for step in range(start_step + 1, max_steps + 1):
        visual_step = int(config["vis_interval"]) > 0 and (
            step % int(config["vis_interval"]) == 0 or step == max_steps
        )
        report_step = (
            (
                bool(config.get("report_first_step", True))
                and step == start_step + 1
            )
            or step % eval_interval == 0
            or step == max_steps
            or visual_step
        )
        if addition_model is not None:
            addition_model.train(bool(config.get("train_addition_model", True)))
        if train_v3:
            v3.train()
        zero = torch.zeros((), device=device)
        v3_losses = None
        v3_total_loss = zero
        triplet_self_recon_loss = zero
        if train_input_mode == "fixed_v3_codes":
            content_vq, target_indices = sample_fixed_code_batch(
                fixed_train_codes,
                batch_size=int(config["batch_size"]),
                device=device,
            )
            v3_recon_loss = torch.zeros((), device=device)
        elif train_input_mode in page_train_modes:
            batch = next(train_iter)
            images = batch["images"].to(device, non_blocking=True)
            content_labels = batch["content_labels"].to(device, non_blocking=True)
            page_forward = forward_v3_page(
                v3,
                images,
                v3_loss_fn,
                freeze_codebook=bool(
                    config.get("v3_freeze_codebook", not train_v3)
                ),
            )
            emb_c = page_forward.raw_content
            emb_s = page_forward.style
            page_content_vq = page_forward.content_vq
            page_target_indices = page_forward.target_indices
            v3_losses = page_forward.losses
            v3_total_loss = v3_losses["total_loss"]
            v3_recon_loss = v3_losses["recon_loss"]
            if train_input_mode == "v3_page_sync":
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
            elif train_input_mode == "v3_page_plus_triplet":
                addition_batch = next(addition_train_iter)
                addition_images = addition_batch["images"].to(
                    device, non_blocking=True
                )
                with freeze_batchnorm_running_stats(v3.model.encoder):
                    if addition_model.uses_native_vq:
                        (
                            _,
                            addition_emb_s,
                            addition_decoder_content_vq,
                            content_vq,
                            target_indices,
                            _,
                        ) = v3.encode_and_quantize_native(
                            addition_images,
                            freeze_codebook=True,
                        )
                    else:
                        _, addition_emb_s, content_vq, target_indices, _ = (
                            v3.encode_and_quantize(
                                addition_images,
                                freeze_codebook=True,
                            )
                        )
                        addition_decoder_content_vq = content_vq
                if triplet_self_recon_loss_weight > 0.0:
                    triplet_self_recon_loss = triplet_self_reconstruction_loss(
                        v3,
                        addition_decoder_content_vq,
                        addition_emb_s,
                        addition_images,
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
        codebook_l2_before_step = codebook_l2_from_initial(v3, initial_v3_codebook)
        plus_loss = zero
        plus_l1_loss = zero
        target_grad_mse_loss = zero
        target_grad_l1_loss = zero
        pred_direction_loss = zero
        target_direction_loss = zero
        raw_plus_loss = zero
        target_vq_ce_loss = zero
        projector_recon_loss = zero
        symmetry_loss = zero
        commit_loss = zero
        prediction_direction_objective = zero
        weighted_addition_loss = zero
        effective_target_grad_weight = 0.0
        pred_codebook_update_enabled = False
        pred_codebook_ema_weight = None
        arithmetic_scale_ceiling = scheduled_arithmetic_encoder_scale(
            arithmetic_encoder_grad_scale,
            step,
            start_step=arithmetic_encoder_grad_start_step,
            warmup_steps=arithmetic_encoder_grad_warmup_steps,
        )
        effective_arithmetic_encoder_scale = arithmetic_scale_ceiling

        if addition_enabled:
            a = content_vq[:, 0]
            b = content_vq[:, 1]
            c = content_vq[:, 2]
            if train_v3:
                if ratio_capped_arithmetic and arithmetic_scale_ceiling <= 0.0:
                    a = a.detach()
                    b = b.detach()
                    c = c.detach()
                elif not ratio_capped_arithmetic:
                    a = scale_gradient(a, arithmetic_scale_ceiling)
                    b = scale_gradient(b, arithmetic_scale_ceiling)
                    c = scale_gradient(c, arithmetic_scale_ceiling)
            (
                pred_codebook_update_enabled,
                pred_codebook_ema_weight,
            ) = prediction_codebook_update_state(
                config,
                step,
                codebook_l2_before_step,
            )
            effective_target_grad_weight = scheduled_target_grad_weight(
                target_grad_weight,
                step,
                start_step=target_grad_start_step,
                warmup_steps=target_grad_warmup_steps,
            )
            addition_objective = compute_addition_objective(
                addition_model=addition_model,
                v3=v3,
                a=a,
                b=b,
                c=c,
                target_indices=target_indices,
                projector_content=content_vq,
                mse_weight=plus_loss_weight,
                l1_weight=plus_l1_loss_weight,
                target_grad_weight=effective_target_grad_weight,
                target_mse_weight=target_grad_mse_loss_weight,
                target_l1_weight=target_grad_l1_loss_weight,
                raw_mse_weight=raw_plus_loss_weight,
                target_vq_ce_weight=target_vq_ce_loss_weight,
                target_vq_ce_temperature=target_vq_ce_temperature,
                target_vq_ce_mode=target_vq_ce_mode,
                target_vq_soft_temperature=target_vq_soft_temperature,
                target_vq_soft_top_k=target_vq_soft_top_k,
                projector_recon_weight=projector_recon_loss_weight,
                symmetry_weight=symmetry_loss_weight,
                commitment_weight=pred_commit_loss_weight,
                use_symmetry=use_symmetry,
                update_codebook=pred_codebook_update_enabled,
                codebook_ema_weight=pred_codebook_ema_weight,
            )
            plus_loss = addition_objective.pred_mse
            plus_l1_loss = addition_objective.pred_l1
            target_grad_mse_loss = addition_objective.target_mse
            target_grad_l1_loss = addition_objective.target_l1
            pred_direction_loss = addition_objective.pred_direction
            target_direction_loss = addition_objective.target_direction
            raw_plus_loss = addition_objective.raw_mse
            target_vq_ce_loss = addition_objective.target_vq_ce
            projector_recon_loss = addition_objective.projector_reconstruction
            symmetry_loss = addition_objective.symmetry
            commit_loss = addition_objective.commitment
            prediction_direction_objective = addition_objective.prediction_objective
            weighted_addition_loss = addition_objective.total
        weighted_v3_loss = (
            v3_recon_loss_weight * v3_recon_loss
            + v3_loss_weight * v3_total_loss
        )
        weighted_triplet_self_recon_loss = (
            triplet_self_recon_loss_weight * triplet_self_recon_loss
        )
        weighted_non_arithmetic_v3_loss = (
            weighted_v3_loss + weighted_triplet_self_recon_loss
        )
        loss = weighted_addition_loss + weighted_non_arithmetic_v3_loss
        component_grad_metrics = {
            "optim_v3_encoder_grad_norm": None,
            "optim_prediction_encoder_grad_norm": None,
            "optim_target_encoder_grad_norm": None,
            "optim_arithmetic_encoder_grad_norm": None,
            "optim_arithmetic_to_v3_encoder_grad_ratio": None,
            "optim_raw_arithmetic_encoder_grad_norm": None,
            "optim_raw_arithmetic_to_v3_encoder_grad_ratio": None,
            "optim_triplet_recon_encoder_grad_norm": None,
        }
        if report_step and train_v3 and not ratio_capped_arithmetic:
            encoder_params = list(v3.model.encoder.parameters())
            v3_encoder_grad = grad_global_norm_for_loss(
                weighted_v3_loss, encoder_params
            )
            prediction_encoder_grad = grad_global_norm_for_loss(
                prediction_direction_objective, encoder_params
            )
            target_encoder_grad = grad_global_norm_for_loss(
                target_direction_loss, encoder_params
            )
            arithmetic_encoder_grad = grad_global_norm_for_loss(
                weighted_addition_loss, encoder_params
            )
            triplet_recon_encoder_grad = grad_global_norm_for_loss(
                weighted_triplet_self_recon_loss, encoder_params
            )
            component_grad_metrics = {
                "optim_v3_encoder_grad_norm": v3_encoder_grad,
                "optim_prediction_encoder_grad_norm": prediction_encoder_grad,
                "optim_target_encoder_grad_norm": target_encoder_grad,
                "optim_arithmetic_encoder_grad_norm": arithmetic_encoder_grad,
                "optim_arithmetic_to_v3_encoder_grad_ratio": (
                    arithmetic_encoder_grad / max(v3_encoder_grad, 1e-12)
                ),
                "optim_raw_arithmetic_encoder_grad_norm": arithmetic_encoder_grad,
                "optim_raw_arithmetic_to_v3_encoder_grad_ratio": (
                    arithmetic_encoder_grad / max(v3_encoder_grad, 1e-12)
                ),
                "optim_triplet_recon_encoder_grad_norm": (
                    triplet_recon_encoder_grad
                ),
            }
        optim_addition_lr = optimizer_group_lr(optimizer, "addition")
        optim_v3_lr = optimizer_group_lr(optimizer, "v3")
        if ratio_capped_arithmetic and arithmetic_scale_ceiling > 0.0:
            backward_metrics = backward_with_arithmetic_encoder_cap(
                optimizer=optimizer,
                v3_loss=weighted_non_arithmetic_v3_loss,
                addition_loss=weighted_addition_loss,
                encoder_parameters=v3.model.encoder.parameters(),
                scale_ceiling=arithmetic_scale_ceiling,
                max_ratio=arithmetic_encoder_max_grad_ratio,
            )
            effective_arithmetic_encoder_scale = backward_metrics["effective_scale"]
            component_grad_metrics.update(
                {
                    "optim_v3_encoder_grad_norm": backward_metrics[
                        "v3_encoder_grad_norm"
                    ],
                    "optim_arithmetic_encoder_grad_norm": backward_metrics[
                        "applied_arithmetic_encoder_grad_norm"
                    ],
                    "optim_arithmetic_to_v3_encoder_grad_ratio": backward_metrics[
                        "applied_ratio"
                    ],
                    "optim_raw_arithmetic_encoder_grad_norm": backward_metrics[
                        "raw_arithmetic_encoder_grad_norm"
                    ],
                    "optim_raw_arithmetic_to_v3_encoder_grad_ratio": (
                        backward_metrics["raw_arithmetic_encoder_grad_norm"]
                        / max(backward_metrics["v3_encoder_grad_norm"], 1e-12)
                    ),
                }
            )
        else:
            optimizer.zero_grad(set_to_none=True)
            loss.backward()
        optim_plus_grad_norm = (
            grad_global_norm(addition_model.parameters())
            if addition_model is not None
            else 0.0
        )
        optim_v3_grad_norm = grad_global_norm(v3.model.parameters()) if train_v3 else 0.0
        optimizer.step()
        if scheduler is not None and steps_per_epoch > 0 and step % steps_per_epoch == 0:
            scheduler.step()
        codebook_l2_after_step = codebook_l2_from_initial(v3, initial_v3_codebook)

        if report_step:
            v3_diag_payload = None
            run_v3_diagnostics = train_v3 and should_run_v3_diagnostics(
                step, start_step, max_steps, v3_diag_interval
            )
            if mapping_mutable:
                mapping, current_majority_code_to_number = refresh_codebook_mapping(
                    v3,
                    config,
                    run_dir,
                    number_to_letter,
                    step=step if run_v3_diagnostics else None,
                )
                if addition_supervision_mode != "canonical_label_codes":
                    code_to_number = current_majority_code_to_number
            mapping_agreement = compare_code_majority_mappings(
                fixed_mapping.get("code_to_label", {}),
                mapping.get("code_to_label", {}),
            )
            mapping_agreement_au = compare_code_majority_mappings(
                fixed_mapping.get("code_to_label", {}),
                mapping.get("code_to_label", {}),
                label_max=int(config["number_max"]),
            )
            mlccr_metrics = majority_label_code_consistency_from_mapping(
                mapping,
                label_counts=(int(config["number_max"]) + 1, len(content_symbols)),
            )
            if run_v3_diagnostics:
                v3_diag_payload = compute_v3_content_diagnostics(
                    v3_wrapper=v3,
                    letter_dir=resolve_path(
                        config.get("v3_diag_dir", config["letter_eval_dir"])
                    ),
                    batch_size=int(config.get("eval_batch_size", config["batch_size"])),
                    fragment_len=int(config["fragment_len"]),
                    max_pages=v3_diag_max_pages,
                    number_min=int(config.get("v3_diag_number_min", 0)),
                    number_max=int(
                        config.get("v3_diag_number_max", len(content_symbols) - 1)
                    ),
                    number_to_letter=number_to_letter,
                    content_symbols=content_symbols,
                    initial_codebook=initial_v3_codebook,
                    reference_assignments=v3_assignment_reference,
                    step=step,
                )
                current_assignments = v3_diag_payload.pop("_assignment_indices")
                if v3_assignment_reference is None:
                    v3_assignment_reference = current_assignments.detach().cpu().clone()
                    v3_diag_payload["summary"]["assignment_agreement"] = 1.0
                    assignment_reference_path.write_text(
                        json.dumps(v3_assignment_reference.tolist()),
                        encoding="utf-8",
                    )
                save_json(v3_diag_payload, run_dir / "v3_diagnostics_latest.json")
                save_json(v3_diag_payload, run_dir / f"v3_diagnostics_step_{step}.json")
            v3.eval()
            eval_kwargs = {
                "addition_model": addition_model,
                "v3_wrapper": v3,
                "code_to_number": code_to_number,
                "fixed_code_to_number": fixed_code_to_number,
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
                "triplet_self_recon_loss_weight": (
                    triplet_self_recon_loss_weight
                ),
                "number_count": int(config["number_max"]) + 1,
            }
            if not addition_enabled:
                train_eval = empty_addition_eval()
                eval_eval = empty_addition_eval()
            elif train_input_mode == "fixed_v3_codes":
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
            train_label_majority_code_eval = None
            eval_label_majority_code_eval = None
            if addition_enabled:
                current_label_to_code = label_majority_codes_from_mapping(mapping)
                train_label_majority_code_eval = evaluate_label_majority_code_arithmetic(
                    addition_model=addition_model,
                    v3_wrapper=v3,
                    triplets=train_triplets,
                    label_to_code=current_label_to_code,
                )
                eval_label_majority_code_eval = evaluate_label_majority_code_arithmetic(
                    addition_model=addition_model,
                    v3_wrapper=v3,
                    triplets=eval_triplets,
                    label_to_code=current_label_to_code,
                )
            canonical_table_eval = None
            if canonical_label_to_code is not None and addition_enabled:
                canonical_table_eval = evaluate_canonical_arithmetic_table(
                    addition_model=addition_model,
                    v3_wrapper=v3,
                    triplets=triplets,
                    label_to_code=canonical_label_to_code,
                    temperature=target_vq_ce_temperature,
                )
            train_v3_recon_eval = {"v3_recon_loss": None}
            eval_v3_recon_eval = {"v3_recon_loss": None}
            train_v3_page_eval = None
            eval_v3_page_eval = None
            if train_input_mode == "image" and bool(
                config.get("eval_v3_reconstruction", True)
            ):
                train_v3_recon_eval = evaluate_v3_reconstruction(v3, train_eval_loader)
                eval_v3_recon_eval = evaluate_v3_reconstruction(v3, eval_loader)
            elif train_input_mode in page_train_modes:
                train_v3_eval_max_batches = int(
                    config.get(
                        "train_v3_eval_max_batches",
                        config.get("v3_eval_max_batches", 0),
                    )
                )
                eval_v3_eval_max_batches = int(
                    config.get(
                        "eval_v3_eval_max_batches",
                        config.get("v3_eval_max_batches", 0),
                    )
                )
                if train_v3_eval_loader is not None:
                    train_v3_page_eval = evaluate_v3_page_loss(
                        v3,
                        v3_loss_fn,
                        train_v3_eval_loader,
                        max_batches=train_v3_eval_max_batches,
                    )
                eval_v3_page_eval = evaluate_v3_page_loss(
                    v3,
                    v3_loss_fn,
                    eval_v3_page_loader,
                    max_batches=eval_v3_eval_max_batches,
                )
                if train_v3_page_eval is not None:
                    train_v3_recon_eval = {
                        "v3_recon_loss": train_v3_page_eval["v3_recon_loss"]
                    }
                eval_v3_recon_eval = {"v3_recon_loss": eval_v3_page_eval["v3_recon_loss"]}
            train_target_direction_eval = effective_target_grad_weight * (
                resolved_target_grad_mse_loss_weight * train_eval["plus_loss"]
                + resolved_target_grad_l1_loss_weight * train_eval["plus_l1_loss"]
            )
            eval_target_direction_eval = effective_target_grad_weight * (
                resolved_target_grad_mse_loss_weight * eval_eval["plus_loss"]
                + resolved_target_grad_l1_loss_weight * eval_eval["plus_l1_loss"]
            )
            train_joint_selection_loss = train_eval["loss"] + train_target_direction_eval
            eval_joint_selection_loss = eval_eval["loss"] + eval_target_direction_eval
            if train_v3_page_eval is not None:
                train_joint_selection_loss += (
                    v3_loss_weight * train_v3_page_eval["v3_total_loss"]
                    + v3_recon_loss_weight * train_v3_page_eval["v3_recon_loss"]
                )
            if eval_v3_page_eval is not None:
                eval_joint_selection_loss += (
                    v3_loss_weight * eval_v3_page_eval["v3_total_loss"]
                    + v3_recon_loss_weight * eval_v3_page_eval["v3_recon_loss"]
                )
            row = {
                "step": step,
                "epoch": (step - 1) // max(steps_per_epoch, 1) + 1,
                "completed_epochs": step / max(steps_per_epoch, 1),
                "optim_loss": float(loss.item()),
                "optim_plus_loss": float(plus_loss.item()),
                "optim_plus_l1_loss": float(plus_l1_loss.item()),
                "optim_pred_direction_loss": float(pred_direction_loss.item()),
                "optim_target_grad_mse_loss": float(target_grad_mse_loss.item()),
                "optim_target_grad_l1_loss": float(target_grad_l1_loss.item()),
                "optim_target_direction_loss": float(target_direction_loss.item()),
                "optim_target_grad_weight": effective_target_grad_weight,
                "optim_arithmetic_encoder_grad_scale": effective_arithmetic_encoder_scale,
                "optim_arithmetic_encoder_grad_scale_ceiling": arithmetic_scale_ceiling,
                "optim_arithmetic_encoder_max_grad_ratio": arithmetic_encoder_max_grad_ratio,
                "optim_raw_plus_loss": float(raw_plus_loss.item()),
                "optim_target_vq_ce_loss": float(target_vq_ce_loss.item()),
                "optim_projector_recon_loss": float(projector_recon_loss.item()),
                "optim_symmetry_loss": float(symmetry_loss.item()),
                "optim_commit_loss": float(commit_loss.item()),
                "optim_v3_recon_loss": float(v3_recon_loss.item()),
                "optim_triplet_self_recon_loss": float(
                    triplet_self_recon_loss.item()
                ),
                "optim_weighted_triplet_self_recon_loss": float(
                    weighted_triplet_self_recon_loss.item()
                ),
                "optim_pred_codebook_update_enabled": float(pred_codebook_update_enabled),
                "optim_pred_codebook_ema_update_weight": (
                    0.0 if pred_codebook_ema_weight is None else float(pred_codebook_ema_weight)
                ),
                "optim_codebook_l2_from_init": codebook_l2_after_step,
                "optim_addition_max_abs_drift": module_max_abs_drift(
                    addition_model, initial_addition_state
                ),
                "optim_weighted_v3_loss": float(weighted_v3_loss.item()),
                "optim_weighted_non_arithmetic_v3_loss": float(
                    weighted_non_arithmetic_v3_loss.item()
                ),
                "optim_weighted_addition_loss": float(weighted_addition_loss.item()),
                "optim_plus_grad_norm": optim_plus_grad_norm,
                "optim_v3_grad_norm": optim_v3_grad_norm,
                "optim_addition_lr": optim_addition_lr,
                "optim_v3_lr": optim_v3_lr,
                "train_target_direction_eval": train_target_direction_eval,
                "eval_target_direction_eval": eval_target_direction_eval,
                "train_joint_selection_loss": train_joint_selection_loss,
                "eval_joint_selection_loss": eval_joint_selection_loss,
                "train_v3_recon_loss": train_v3_recon_eval["v3_recon_loss"],
                "eval_v3_recon_loss": eval_v3_recon_eval["v3_recon_loss"],
                "v3_mapping_majority_agreement": mapping_agreement["agreement"],
                "v3_mapping_matching_code_count": mapping_agreement[
                    "matching_code_count"
                ],
                "v3_mapping_compared_code_count": mapping_agreement[
                    "compared_code_count"
                ],
                "v3_mapping_majority_agreement_au": mapping_agreement_au[
                    "agreement"
                ],
                "v3_mapping_matching_code_count_au": mapping_agreement_au[
                    "matching_code_count"
                ],
                "v3_mapping_compared_code_count_au": mapping_agreement_au[
                    "compared_code_count"
                ],
                "canonical_table_accuracy": (
                    None
                    if canonical_table_eval is None
                    else canonical_table_eval["canonical_table_accuracy"]
                ),
                "canonical_table_ce": (
                    None
                    if canonical_table_eval is None
                    else canonical_table_eval["canonical_table_ce"]
                ),
                "canonical_table_min_target_probability": (
                    None
                    if canonical_table_eval is None
                    else canonical_table_eval[
                        "canonical_table_min_target_probability"
                    ]
                ),
                "canonical_table_min_logit_margin": (
                    None
                    if canonical_table_eval is None
                    else canonical_table_eval["canonical_table_min_logit_margin"]
                ),
                "canonical_table_count": (
                    None
                    if canonical_table_eval is None
                    else canonical_table_eval["canonical_table_count"]
                ),
            }
            row.update(component_grad_metrics)
            row.update(flatten_v3_losses("optim", v3_losses))
            row.update(flatten_v3_eval_losses("train", train_v3_page_eval))
            row.update(flatten_v3_eval_losses("eval", eval_v3_page_eval))
            row.update(flatten_eval("train", train_eval))
            row.update(flatten_eval("eval", eval_eval))
            row.update(mlccr_metrics)
            row.update(
                flatten_label_majority_code_eval(
                    "train", train_label_majority_code_eval
                )
            )
            row.update(
                flatten_label_majority_code_eval(
                    "eval", eval_label_majority_code_eval
                )
            )
            row.update(flatten_v3_diagnostics(v3_diag_payload))
            append_metrics(metrics_csv, metrics_jsonl, row)
            checkpoint_eval = dict(eval_eval)
            checkpoint_eval["joint_selection_loss"] = eval_joint_selection_loss
            checkpoint_eval["target_direction_loss"] = eval_target_direction_eval
            checkpoint_eval.update(mlccr_metrics)
            if eval_label_majority_code_eval is not None:
                checkpoint_eval.update(eval_label_majority_code_eval)
            if canonical_table_eval is not None:
                checkpoint_eval.update(
                    {
                        key: canonical_table_eval[key]
                        for key in (
                            "canonical_table_accuracy",
                            "canonical_table_ce",
                            "canonical_table_min_target_probability",
                            "canonical_table_min_logit_margin",
                            "canonical_table_count",
                        )
                    }
                )
            if eval_v3_page_eval is not None:
                checkpoint_eval["v3_total_loss"] = eval_v3_page_eval["v3_total_loss"]
                checkpoint_eval["v3_recon_loss"] = eval_v3_page_eval["v3_recon_loss"]
            state = make_state(
                step,
                addition_model,
                optimizer,
                config,
                checkpoint_eval,
                v3=v3,
                scheduler=scheduler,
            )
            torch.save(state, run_dir / "latest.pt")
            if checkpoint_metric not in checkpoint_eval:
                raise ValueError(
                    f"checkpoint_selection_metric={checkpoint_metric!r} is not available."
                )
            topk.update(float(checkpoint_eval[checkpoint_metric]), step, state)
            if (
                addition_enabled
                and addition_supervision_mode == "perceptual_vq"
            ):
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
                    code_to_number=code_to_number,
                    render_examples=visual_step,
                )
            else:
                vis_dir = run_dir / "vis"
                vis_dir.mkdir(parents=True, exist_ok=True)
                plot_metrics(metrics_csv, vis_dir / "metrics.png")
                plot_loss_curves(metrics_csv, vis_dir / "loss_curves.png")
                plot_v3_diagnostics(metrics_csv, vis_dir / "v3_diagnostics.png")
            diag_text = ""
            if v3_diag_payload is not None:
                diag_summary = v3_diag_payload["summary"]
                diag_text = (
                    f" v3_code_purity={diag_summary['codebook_purity']:.4f}"
                    f" active={diag_summary['active_codes']}"
                    f" perplexity={diag_summary['usage_perplexity']:.2f}"
                    f" style_leak={diag_summary['content_style_leakage_over_chance']:.4f}"
                    f" codebook_l2={diag_summary['codebook_l2_from_init']:.4f}"
                )
            eval_v3_recon_text = (
                "nan"
                if eval_v3_recon_eval["v3_recon_loss"] is None
                else f"{eval_v3_recon_eval['v3_recon_loss']:.6f}"
            )
            codebook_l2_text = "nan" if codebook_l2_after_step is None else f"{codebook_l2_after_step:.4f}"
            mlccr_add = mlccr_metrics[f"mlccr_{int(config['number_max']) + 1}"]
            mlccr_all = mlccr_metrics[f"mlccr_{len(content_symbols)}"]
            lmca_text = (
                "nan"
                if eval_label_majority_code_eval is None
                else f"{eval_label_majority_code_eval['label_majority_code_accuracy']:.4f}"
            )
            print(
                f"step={step} loss={eval_eval['loss']:.6f} "
                f"v3_recon={v3_recon_loss.item():.6f} "
                f"eval_v3_recon={eval_v3_recon_text} "
                f"eval_num_acc={eval_eval['number_accuracy']:.4f} "
                f"eval_code_acc={eval_eval['code_accuracy']:.4f} "
                f"lmca={lmca_text} "
                f"mlccr_add={mlccr_add:.4f} "
                f"mlccr_all={mlccr_all:.4f}"
                f" pred_cb_update={int(pred_codebook_update_enabled)}"
                f" cb_l2={codebook_l2_text}"
                f"{diag_text}"
            )
            if canonical_table_eval is not None:
                print(
                    "canonical_table "
                    f"accuracy={canonical_table_eval['canonical_table_accuracy']:.6f} "
                    f"ce={canonical_table_eval['canonical_table_ce']:.6f} "
                    "min_prob="
                    f"{canonical_table_eval['canonical_table_min_target_probability']:.6f} "
                    "min_margin="
                    f"{canonical_table_eval['canonical_table_min_logit_margin']:.6f}"
                )
            if canonical_gate_required:
                canonical_gate_streak, gate_passed_now = (
                    update_canonical_gate_streak(
                        canonical_table_eval,
                        canonical_gate_streak,
                        required_accuracy=canonical_gate_accuracy,
                        required_min_target_probability=(
                            canonical_gate_min_target_probability
                        ),
                        required_streak=canonical_gate_patience,
                    )
                )
                gate_payload = {
                    "status": (
                        "passed" if gate_passed_now else "pending"
                    ),
                    "step": step,
                    "required_accuracy": canonical_gate_accuracy,
                    "required_min_target_probability": (
                        canonical_gate_min_target_probability
                    ),
                    "required_consecutive_evaluations": canonical_gate_patience,
                    "consecutive_passing_evaluations": canonical_gate_streak,
                    "metrics": {
                        key: canonical_table_eval[key]
                        for key in (
                            "canonical_table_accuracy",
                            "canonical_table_ce",
                            "canonical_table_min_target_probability",
                            "canonical_table_min_logit_margin",
                            "canonical_table_count",
                        )
                    },
                }
                save_json(gate_payload, run_dir / "canonical_teacher_gate.json")
                if gate_passed_now:
                    canonical_gate_passed = True
                    print(f"Canonical teacher gate passed at step {step}.")
                    break
            if train_v3:
                v3.train()

    if canonical_gate_required and not canonical_gate_passed:
        save_json(
            {
                "status": "failed",
                "step": max_steps,
                "required_accuracy": canonical_gate_accuracy,
                "required_min_target_probability": (
                    canonical_gate_min_target_probability
                ),
                "required_consecutive_evaluations": canonical_gate_patience,
                "consecutive_passing_evaluations": canonical_gate_streak,
            },
            run_dir / "canonical_teacher_gate.json",
        )
        raise RuntimeError(
            "Canonical teacher failed the CATA/min-probability gate by max_steps."
        )

    if (
        addition_enabled
        and addition_supervision_mode == "perceptual_vq"
        and (run_dir / "best_1.pt").exists()
    ):
        best_state = torch.load(run_dir / "best_1.pt", map_location=device)
        addition_model.load_state_dict(best_state["addition_model"])
        if "v3_model" in best_state:
            v3.model.load_state_dict(best_state["v3_model"])
        addition_model.eval()
        v3.eval()
        best_step = int(best_state["step"])
        if mapping_mutable:
            best_mapping = estimate_codebook_mapping(
                v3_wrapper=v3,
                letter_dir=resolve_path(config["letter_train_dir"]),
                batch_size=int(config.get("eval_batch_size", config["batch_size"])),
                fragment_len=int(config["fragment_len"]),
                max_pages=int(config["mapping_max_pages"]),
                content_symbols=content_symbols,
            )
            best_code_to_number = code_mapping_to_number(best_mapping, number_to_letter)
        else:
            best_mapping, best_code_to_number = mapping, code_to_number
        save_json(best_mapping, run_dir / "v3_codebook_mapping_best_1.json")
        best_eval_kwargs = dict(eval_kwargs, code_to_number=best_code_to_number)
        if train_input_mode == "fixed_v3_codes":
            best_train_eval = evaluate_fixed_codes(
                fixed_codes=fixed_train_codes,
                batch_size=int(config.get("eval_batch_size", config["batch_size"])),
                **best_eval_kwargs,
            )
            best_eval = evaluate_fixed_codes(
                fixed_codes=fixed_eval_codes,
                batch_size=int(config.get("eval_batch_size", config["batch_size"])),
                **best_eval_kwargs,
            )
        else:
            best_train_eval = evaluate_loader(loader=train_eval_loader, **best_eval_kwargs)
            best_eval = evaluate_loader(loader=eval_loader, **best_eval_kwargs)
        best_lmca = evaluate_label_majority_code_arithmetic(
            addition_model=addition_model, v3_wrapper=v3, triplets=eval_triplets,
            label_to_code=label_majority_codes_from_mapping(best_mapping),
        )
        save_json({
            "checkpoint": "best_1.pt", "step": best_step,
            "selection_metric": checkpoint_metric,
            "selection_value": float(best_state["eval_metrics"][checkpoint_metric]),
            **flatten_eval("eval", best_eval),
            **flatten_label_majority_code_eval("eval", best_lmca),
        }, run_dir / "best_1_evaluation.json")
        write_visuals(
            run_dir=run_dir, metrics_csv=metrics_csv,
            train_eval=best_train_eval, eval_eval=best_eval,
            addition_model=addition_model, v3_wrapper=v3, eval_loader=eval_loader,
            step=best_step, num_examples=int(config["vis_num_examples"]),
            sample_seed=int(config.get("vis_sample_seed", config["seed"])),
            triplet_grid_keep_last=int(config.get("triplet_grid_keep_last", 3)),
            code_to_number=best_code_to_number,
            artifact_tag=f"best_1_step_{best_step}",
        )
    return run_dir


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--config", required=True)
    parser.add_argument("--max_steps", type=int, default=None)
    parser.add_argument("--batch_size", type=int, default=None)
    parser.add_argument("--addition_batch_size", type=int, default=None)
    parser.add_argument("--eval_interval", type=int, default=None)
    parser.add_argument("--device", type=str, default=None)
    parser.add_argument("--run_name", type=str, default=None)
    parser.add_argument("--v3_config", type=str, default=None)
    parser.add_argument("--v3_checkpoint", type=str, default=None)
    parser.add_argument(
        "--v3_init_mode", choices=("checkpoint", "random"), default=None
    )
    parser.add_argument(
        "--operation_space",
        choices=("identity", "native_vq", "fixed_random", "pca", "learned"),
        default=None,
    )
    parser.add_argument("--operation_dim", type=int, default=None)
    parser.add_argument("--learning_rate", type=float, default=None)
    parser.add_argument("--weight_decay", type=float, default=None)
    parser.add_argument("--plus_hidden_dim", type=int, default=None)
    parser.add_argument("--plus_hidden_layers", type=int, default=None)
    parser.add_argument("--addition_init_checkpoint", type=str, default=None)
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
    parser.add_argument("--mapping_max_pages", type=int, default=None)
    parser.add_argument("--v3_eval_batch_size", type=int, default=None)
    parser.add_argument("--v3_eval_max_batches", type=int, default=None)
    parser.add_argument("--pred_codebook_update_start_step", type=int, default=None)
    parser.add_argument("--pred_codebook_update_interval", type=int, default=None)
    parser.add_argument("--pred_codebook_ema_update_weight", type=float, default=None)
    parser.add_argument("--pred_codebook_max_l2_from_init", type=float, default=None)
    parser.add_argument("--target_grad_weight", type=float, default=None)
    parser.add_argument("--target_grad_start_step", type=int, default=None)
    parser.add_argument("--target_grad_warmup_steps", type=int, default=None)
    parser.add_argument("--target_grad_mse_loss_weight", type=float, default=None)
    parser.add_argument("--target_grad_l1_loss_weight", type=float, default=None)
    parser.add_argument("--arithmetic_encoder_grad_scale", type=float, default=None)
    parser.add_argument("--arithmetic_encoder_grad_start_step", type=int, default=None)
    parser.add_argument("--arithmetic_encoder_grad_warmup_steps", type=int, default=None)
    parser.add_argument("--arithmetic_encoder_max_grad_ratio", type=float, default=None)
    parser.add_argument(
        "--canonical_gate_required",
        action=argparse.BooleanOptionalAction,
        default=None,
    )
    args = parser.parse_args()

    config = load_yaml(args.config)
    config = apply_cli_overrides(config, args)
    run_dir = train(config)
    print(f"Run saved to {run_dir}")


if __name__ == "__main__":
    main()
