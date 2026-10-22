from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

import torch


ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from src.adapt import (
    build_teacher_addition_model,
    estimate_adaptation_source_mapping,
    evaluate_adaptation_objective,
    make_limited_page_loader,
    mapping_to_int_labels,
)
from src.eval import compare_code_majority_mappings, label_majority_codes_from_mapping
from src.data import enumerate_int_triplets, normalize_content_symbols
from src.train import build_v3_loss, choose_device, resolve_path, resolve_v3_checkpoint
from src.v3_wrapper import FrozenV3, load_yaml, save_json


def evaluate_checkpoint(run_dir: Path, checkpoint_name: str, device_name: str) -> Path:
    config = load_yaml(run_dir / "config.yaml")
    content_symbols = normalize_content_symbols(config.get("content_symbols"))
    device = choose_device(device_name)
    v3_config, v3_checkpoint = resolve_v3_checkpoint(
        config["v3_config"], config["v3_checkpoint"]
    )
    v3 = FrozenV3(
        v3_root=resolve_path(config["v3_root"]),
        v3_config_path=v3_config,
        v3_checkpoint_path=v3_checkpoint,
        device=device,
        trainable=False,
        freeze_codebook=True,
    )
    addition_model, _, _ = build_teacher_addition_model(
        v3, config["source_plus_checkpoint"]
    )
    checkpoint_path = run_dir / checkpoint_name
    checkpoint = torch.load(checkpoint_path, map_location=device)
    v3.model.load_state_dict(checkpoint["v3_model"])
    addition_model.load_state_dict(checkpoint["addition_model"])

    initial_mapping_path = run_dir / "source_code_to_letter_mapping_initial.json"
    if not initial_mapping_path.is_file():
        initial_mapping_path = run_dir / "source_code_to_letter_mapping.json"
    fixed_mapping = json.loads(
        initial_mapping_path.read_text(encoding="utf-8")
    )
    fixed_code_to_label = mapping_to_int_labels(fixed_mapping)
    current_mapping = estimate_adaptation_source_mapping(v3, config)
    current_code_to_label = mapping_to_int_labels(current_mapping)
    loader = make_limited_page_loader(
        config["ood_val_dir"],
        batch_size=int(config["eval_page_batch_size"]),
        fragment_len=int(config["fragment_len"]),
        n_fragments=int(config.get("v3_n_fragments", len(content_symbols))),
        content_symbols=content_symbols,
        max_pages=int(config.get("val_max_pages", 0)),
    )
    triplets = torch.tensor(
        enumerate_int_triplets(int(config.get("number_min", 0)), int(config.get("number_max", 20))),
        dtype=torch.long, device=device
    )
    objective = evaluate_adaptation_objective(
        v3,
        addition_model,
        loader,
        triplets,
        mode=str(config["adaptation_mode"]),
        triplets_per_page=int(config["addition_triplets_per_page"]),
        mse_weight=float(config["plus_loss_weight"]),
        l1_weight=float(config["plus_l1_loss_weight"]),
        prediction_loss_mode=str(
            config.get("adaptation_prediction_loss", "embedding_distance")
        ),
        target_vq_ce_weight=float(config.get("target_vq_ce_loss_weight", 0.0)),
        pred_commit_weight=float(config.get("pred_commit_loss_weight", 0.0)),
        current_code_to_label=current_code_to_label,
        label_to_majority_code=label_majority_codes_from_mapping(current_mapping),
        fixed_code_to_label=fixed_code_to_label,
        ood_self_recon_weight=float(config.get("ood_self_recon_loss_weight", 0.0)),
        predicted_image_recon_weight=float(
            config.get("predicted_image_recon_loss_weight", 0.0)
        ),
        triplet_self_recon_weight=float(
            config.get("triplet_self_recon_loss_weight", 0.0)
        ),
        triplet_v3_structure_weight=float(
            config.get("triplet_v3_structure_loss_weight", 0.0)
        ),
        v3_loss_fn=(
            build_v3_loss(v3, include_rank=False)
            if float(config.get("triplet_v3_structure_loss_weight", 0.0)) > 0.0
            else None
        ),
    )
    output_path = run_dir / f"{checkpoint_path.stem}_evaluation.json"
    payload = {}
    if output_path.exists():
        payload = json.loads(output_path.read_text(encoding="utf-8"))
    payload.update(
        {
            "checkpoint": checkpoint_name,
            "step": int(checkpoint.get("step", 0)),
            "label_free_val_objective": float(
                checkpoint.get("val_objective", objective["total_objective"])
            ),
            "ood_val_objective": objective,
            "source_mapping_majority_agreement": compare_code_majority_mappings(
                fixed_code_to_label, current_code_to_label
            ),
            "current_source_mapping": current_mapping,
        }
    )
    save_json(payload, output_path)
    return output_path


def main() -> None:
    parser = argparse.ArgumentParser(
        description="Backfill deterministic OOD addition metrics for AGUSA checkpoints."
    )
    parser.add_argument("--run_dir", required=True)
    parser.add_argument(
        "--checkpoint", choices=("best_1.pt", "latest.pt"), required=True
    )
    parser.add_argument("--device", default="cuda")
    args = parser.parse_args()
    output = evaluate_checkpoint(resolve_path(args.run_dir), args.checkpoint, args.device)
    print(f"Wrote {output}")


if __name__ == "__main__":
    main()
