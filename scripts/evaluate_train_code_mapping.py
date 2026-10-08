"""Evaluate the V3 representation associated with a selected train checkpoint."""
from __future__ import annotations

import argparse
import csv
import hashlib
import json
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import torch

from src.data import UppercasePageIndex
from src.train import build_addition_model, choose_device, resolve_path, resolve_v3_checkpoint
from src.v3_diagnostics import compute_v3_content_diagnostics
from src.v3_wrapper import FrozenV3, load_yaml, save_json


def sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for block in iter(lambda: handle.read(1024 * 1024), b""):
            digest.update(block)
    return digest.hexdigest()


def plot_mapping(counts, code_order, symbols, assignment, path, title):
    # Columns are reordered code IDs; every row retains its true symbol label.
    matrix = np.asarray(counts, dtype=np.int64)[code_order].T
    totals = matrix.sum(axis=1, keepdims=True)
    rates = np.divide(matrix, totals, out=np.zeros_like(matrix, dtype=float), where=totals > 0)
    fig, ax = plt.subplots(figsize=(14, 12))
    im = ax.imshow(rates, vmin=0, vmax=1, cmap="Blues", interpolation="nearest")
    code_to_label = assignment["code_to_label"]
    ticks = [f"q{code}\n{symbols[int(code_to_label[str(code)])]}" for code in code_order]
    ax.set_xticks(range(len(code_order)), ticks, fontsize=10)
    ax.set_yticks(range(len(symbols)), list(symbols), fontsize=11)
    ax.set_xlabel("Code ID / Hungarian-matched symbol")
    ax.set_ylabel("True HEX symbol")
    for row in range(len(symbols)):
        for col in range(len(code_order)):
            rate = rates[row, col]
            ax.text(col, row, f"{rate:.2%}", ha="center", va="center", fontsize=10,
                    color="white" if rate > .55 else "#344054")
    ax.set_title(title, fontsize=13)
    fig.colorbar(im, ax=ax, label="Fraction of true-symbol images", shrink=.8)
    fig.tight_layout()
    fig.savefig(path, dpi=180, bbox_inches="tight")
    plt.close(fig)


@torch.no_grad()
def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--run-dir", required=True)
    parser.add_argument("--checkpoint", default="best_1.pt")
    parser.add_argument("--device", default="cuda")
    args = parser.parse_args()
    run_dir = resolve_path(args.run_dir)
    checkpoint_path = run_dir / args.checkpoint
    checkpoint = torch.load(checkpoint_path, map_location="cpu")
    config = checkpoint.get("config", load_yaml(run_dir / "config.yaml"))
    device = choose_device(args.device)
    v3_config, v3_checkpoint = resolve_v3_checkpoint(config["v3_config"], config["v3_checkpoint"])
    v3 = FrozenV3(resolve_path(config["v3_root"]), v3_config, v3_checkpoint,
                  device=device, trainable=False, freeze_codebook=True)
    if "v3_model" in checkpoint:
        v3.model.load_state_dict(checkpoint["v3_model"], strict=True)
    elif config.get("train_v3", False):
        raise ValueError("Trainable-V3 checkpoint has no V3 state; refusing source fallback.")
    if config.get("operation_space") == "fixed_random":
        addition_model, _, _ = build_addition_model(config, v3, device)
        addition_model.load_state_dict(checkpoint["addition_model"], strict=True)
        addition_model.eval()
    symbols = config["content_symbols"]
    eval_dir = resolve_path(config["letter_eval_dir"])
    page_count = len(UppercasePageIndex(
        eval_dir, fragment_len=int(config["fragment_len"]), content_symbols=symbols,
    ).records)
    if page_count == 0:
        raise ValueError(f"No evaluation pages in {eval_dir}")
    payload = compute_v3_content_diagnostics(
        v3_wrapper=v3, letter_dir=eval_dir,
        batch_size=int(config.get("eval_batch_size", 128)),
        fragment_len=int(config["fragment_len"]), max_pages=page_count,
        number_min=0, number_max=len(symbols) - 1,
        number_to_letter=dict(enumerate(symbols)), content_symbols=symbols,
        step=int(checkpoint["step"]),
    )
    payload.pop("_assignment_indices")
    counts = np.asarray(payload["confusion_code_by_label"], dtype=np.int64)
    label_counts = counts.sum(axis=0)
    if not np.all(label_counts == label_counts[0]) or label_counts[0] == 0:
        raise ValueError(f"Evaluation labels are not balanced: {label_counts.tolist()}")
    payload["provenance"] = {
        "checkpoint": str(checkpoint_path), "checkpoint_sha256": sha256(checkpoint_path),
        "checkpoint_step": int(checkpoint["step"]),
        "v3_weights_from": "checkpoint.v3_model" if "v3_model" in checkpoint else str(v3_checkpoint),
        "source_v3_sha256": sha256(v3_checkpoint),
        "eval_dir": str(resolve_path(config["letter_eval_dir"])),
        "max_pages": page_count, "label_counts": label_counts.tolist(),
        "plus_eval_metrics_at_selection": checkpoint.get("eval_metrics", {}),
        "operation_space": config.get("operation_space", "identity"),
    }
    stem = f"v3_{checkpoint_path.stem}"
    save_json(payload, run_dir / f"{stem}_mapping_evaluation.json")
    assignment = payload["hungarian_assignment"]
    accuracy = assignment["accuracy"]
    vis = run_dir / "vis"
    vis.mkdir(exist_ok=True)
    title = (f"{v3_checkpoint.parent.name}\n{checkpoint_path.stem} at step {checkpoint['step']}\n"
             f"Held-out seen styles | Hungarian one-to-one = {accuracy:.4%}\n"
             f"{int(label_counts.sum()):,} fragments; {int(label_counts[0]):,} per symbol")
    plot_mapping(counts, list(range(len(counts))), symbols, assignment,
                 vis / f"{stem}_code_label.png", title)
    order = [assignment["label_to_code"][str(label)] for label in range(len(symbols))]
    plot_mapping(counts, order, symbols, assignment,
                 vis / f"{stem}_hungarian.png", title + " | aligned codes")
    with (run_dir / f"{stem}_mapping.csv").open("w", newline="") as handle:
        writer = csv.writer(handle)
        writer.writerow(["value", "symbol", "hungarian_code", "correct", "count", "accuracy"])
        for label, code in enumerate(order):
            writer.writerow([label, symbols[label], code, counts[code, label], label_counts[label],
                             counts[code, label] / label_counts[label]])
    print(json.dumps({"checkpoint_step": checkpoint["step"], **payload["summary"]}, indent=2), flush=True)


if __name__ == "__main__":
    main()
