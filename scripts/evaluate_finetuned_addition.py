"""Evaluate a fine-tuned V3 with its source frozen operator on random OOD triples."""
from __future__ import annotations

import argparse
from collections import Counter
import csv
import json
import os
from pathlib import Path
import sys

import torch

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from src.adapt import (
    build_teacher_addition_model, estimate_adaptation_source_mapping,
    mapping_to_int_labels,
)
from src.data import enumerate_int_triplets, make_triplet_loader
from src.eval import (
    evaluate_label_majority_code_arithmetic, evaluate_loader,
    label_majority_codes_from_mapping, majority_label_code_consistency_from_mapping,
)
from src.train import choose_device, resolve_path, setup_seed, sha256_file
from src.v3_wrapper import FrozenV3, load_yaml, save_json
from src.visualize import plot_confusion, plot_heatmap, save_triplet_grid


def audited_batches(loader, records):
    for batch in loader:
        for i, numbers in enumerate(batch["numbers"].tolist()):
            row = dict(zip(("a", "b", "c"), numbers))
            for position, name in enumerate(("a", "b", "c")):
                row[f"{name}_style"] = batch["styles"][position][i]
                row[f"{name}_page"] = batch["page_paths"][position][i]
            records.append(row)
        yield batch


@torch.no_grad()
def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--run-dir", required=True)
    parser.add_argument("--teacher-checkpoint", required=True)
    parser.add_argument("--checkpoint", default="best_1.pt")
    parser.add_argument("--samples-per-pair", type=int, default=64)
    parser.add_argument("--sample-seed", type=int, default=20261022)
    parser.add_argument("--device", default="cuda")
    args = parser.parse_args()
    if not os.environ.get("SLURM_JOB_ID"):
        raise RuntimeError("Run this evaluation inside a SLURM allocation, not on login.")
    if args.samples_per_pair <= 0:
        raise ValueError("samples-per-pair must be positive")
    setup_seed(args.sample_seed)
    device = choose_device(args.device)
    if device.type != "cuda" or not torch.cuda.is_available():
        raise RuntimeError("This post-hoc evaluation requires allocated CUDA.")
    print("CUDA:", torch.cuda.get_device_name(0), flush=True)
    run_dir = resolve_path(args.run_dir)
    config = load_yaml(run_dir / "config.yaml")
    if config.get("adaptation_mode") != "v3_only_ood":
        raise ValueError("Expected a V3-only fine-tuning run")
    output_dir = run_dir / f"posthoc_addition_{Path(args.checkpoint).stem}"
    output_dir.mkdir(exist_ok=True)
    symbols = config["content_symbols"]
    initial_path = resolve_path(config["v3_checkpoint"])
    v3 = FrozenV3(
        resolve_path(config["v3_root"]), run_dir / "v3_effective_config.yaml",
        initial_path, device=device, trainable=False, freeze_codebook=True,
    )
    initial = torch.load(initial_path, map_location="cpu")["model"]
    v3.model.load_state_dict(initial, strict=True)
    v3.eval()
    model, teacher_config, teacher = build_teacher_addition_model(
        v3, args.teacher_checkpoint)
    if teacher["prediction_mode"] != "content":
        raise ValueError("Expected the source codeRecon operator")
    if sha256_file(resolve_path(teacher_config["v3_checkpoint"])) != sha256_file(initial_path):
        raise ValueError("Teacher and fine-tuning must start from the same V3 checkpoint")
    teacher_before = {k: v.detach().cpu().clone() for k, v in model.state_dict().items()}
    triplets = enumerate_int_triplets(0, len(symbols) - 1)
    # Repeat the table with samples_per_triplet=1: this uses independent page
    # draws for a/b/c, not the existing multi-sample cyclic style schedule.
    loader = make_triplet_loader(
        triplets=[t for t in triplets for _ in range(args.samples_per_pair)],
        letter_dir=resolve_path(config["ood_test_dir"]),
        number_to_letter=dict(enumerate(symbols)), content_symbols=symbols,
        batch_size=128, fragment_len=int(config["fragment_len"]),
        deterministic=True, sample_seed=args.sample_seed, samples_per_triplet=1,
        num_workers=4, pin_memory=True, prefetch_factor=2,
    )
    style_pages = Counter(r.style for r in loader.dataset.page_index.records)
    if len(set(style_pages.values())) != 1:
        raise ValueError("Expected balanced OOD styles for uniform independent sampling")
    selected_path = run_dir / args.checkpoint
    selected = torch.load(selected_path, map_location="cpu")
    selected_state = selected["v3_model"]
    for key, value in initial.items():
        if key.startswith("vq.") and not torch.equal(value, selected_state[key]):
            raise ValueError(f"Fine-tuning changed frozen VQ state: {key}")
    report = {
        "run": run_dir.name, "checkpoint": args.checkpoint,
        "checkpoint_sha256": sha256_file(selected_path),
        "source_v3_checkpoint": str(initial_path),
        "source_v3_sha256": sha256_file(initial_path), "teacher": teacher,
        "test_dir": str(resolve_path(config["ood_test_dir"])),
        "source_mapping_dir": str(resolve_path(config["source_mapping_dir"])),
        "sample_seed": args.sample_seed, "samples_per_pair": args.samples_per_pair,
        "ordered_pair_count": len(triplets), "style_page_counts": dict(style_pages),
        "sampling": "Each a/b/c independently draws a test page; equal colors allowed.",
        "states": {},
    }
    reference_records = None
    fixed_mapping = None
    for name, step, state in (("initial", 0, initial),
                              ("best", int(selected["step"]), selected_state)):
        v3.model.load_state_dict(state, strict=True)
        v3.eval()
        current_mapping = estimate_adaptation_source_mapping(v3, config)
        code_to_number = mapping_to_int_labels(current_mapping)
        if fixed_mapping is None:
            fixed_mapping = code_to_number
        records = []
        result = evaluate_loader(
            model, v3, audited_batches(loader, records), code_to_number,
            use_symmetry=False, plus_loss_weight=1.0, plus_l1_loss_weight=0.0,
            raw_plus_loss_weight=0.0, symmetry_loss_weight=0.0,
            pred_commit_loss_weight=0.0, number_count=len(symbols),
            fixed_code_to_number=fixed_mapping,
        )
        lmca = evaluate_label_majority_code_arithmetic(
            addition_model=model, v3_wrapper=v3, triplets=triplets,
            label_to_code=label_majority_codes_from_mapping(current_mapping),
        )
        assert result["count"] == len(triplets) * args.samples_per_pair
        assert result["evaluated_pair_count"] == len(triplets)
        assert result["pair_sample_count_min"] == result["pair_sample_count_max"] == args.samples_per_pair
        if reference_records is None:
            reference_records = records
        else:
            assert records == reference_records, "Initial/best test images differ"
        metrics = {key: value for key, value in result.items()
                   if not hasattr(value, "tolist")}
        metrics.update(lmca)
        metrics.update(majority_label_code_consistency_from_mapping(
            current_mapping, label_counts=(len(symbols),)))
        metrics.update(step=step, number_correct=round(result["number_accuracy"] * result["count"]),
                       exact_code_correct=round(result["code_accuracy"] * result["count"]))
        metrics["imperfect_number_pairs"] = [
            {"a": a, "b": b, "c": c, "number_accuracy": float(result["heatmap"][a, b]),
             "count": int(result["heatmap_total"][a, b])}
            for a, b, c in triplets if result["heatmap"][a, b] < 1.0
        ]
        report["states"][name] = metrics
        save_json(current_mapping, output_dir / f"source_mapping_{name}.json")
        with (output_dir / f"pair_accuracy_{name}.csv").open("w", newline="") as stream:
            writer = csv.writer(stream)
            writer.writerow(("a", "b", "c", "number_accuracy", "count"))
            for a, b, c in triplets:
                writer.writerow((a, b, c, float(result["heatmap"][a, b]),
                                 int(result["heatmap_total"][a, b])))
        plot_heatmap(result["heatmap"], output_dir / f"addition_heatmap_{name}.png",
                     f"OOD random colors | {name} step {step}\n"
                     f"Number accuracy {result['number_accuracy']:.4%}\n",
                     total=result["heatmap_total"])
        plot_confusion(result["confusion"], output_dir / f"addition_confusion_{name}.png")
        # Cancel the visualizer's step offset to compare identical examples.
        save_triplet_grid(model, v3, loader, output_dir / f"triplet_grid_{name}.png",
                          num_examples=12, sample_seed=args.sample_seed - step * 1009, step=step,
                          source_name=f"OOD test {name}",
                          code_to_number=code_to_number)
        assert all(torch.equal(value.detach().cpu(), state[key])
                   for key, value in v3.model.state_dict().items()), "V3 changed during eval"
        assert all(torch.equal(value.detach().cpu(), teacher_before[key])
                   for key, value in model.state_dict().items()), "Teacher changed during eval"
        print(name, json.dumps({k: v for k, v in metrics.items()
                                if k != "imperfect_number_pairs"}), flush=True)
    same_style = sum(r["a_style"] == r["b_style"] == r["c_style"] for r in reference_records)
    report.update(same_style_triplets=same_style,
                  mixed_style_triplets=len(reference_records) - same_style,
                  style_counts_by_position={
                      name: dict(Counter(r[f"{name}_style"] for r in reference_records))
                      for name in ("a", "b", "c")},
                  evaluation_state_unchanged=True, frozen_vq_matches_source=True)
    save_json(report, output_dir / "evaluation.json")
    record_dir = ROOT / "experiment_records" / "posthoc" / "20261022_finetuned_addition" / run_dir.name
    record_dir.mkdir(parents=True, exist_ok=True)
    save_json(report, record_dir / "evaluation.json")
    with (output_dir / "triplet_manifest.csv").open("w", newline="") as stream:
        writer = csv.DictWriter(stream, fieldnames=list(reference_records[0]))
        writer.writeheader()
        writer.writerows(reference_records)
    print("Wrote", output_dir, flush=True)


if __name__ == "__main__":
    main()
