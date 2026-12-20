"""Loss and per-style diagnostics for V3 fine-tuning and its frozen-operator control."""
import csv
import json

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np


def recognition_limits(baseline_accuracy):
    return max(0.0, float(baseline_accuracy) - 0.3), 1.0


def plot_codebook_drift(metrics_path, output_path):
    with metrics_path.open(newline="") as handle:
        rows = list(csv.DictReader(handle))
    if not rows or "codebook_atom_mean_l2_drift" not in rows[0]:
        return
    fig, axes = plt.subplots(1, 2, figsize=(12, 4))
    steps = [int(row["step"]) for row in rows]
    for key, label, style in (("codebook_atom_mean_l2_drift", "mean atom L2", "-"),
                              ("codebook_atom_max_l2_drift", "max atom L2", "--")):
        axes[0].plot(steps, [float(row[key]) for row in rows], style, label=label)
    axes[0].set_title("Atom displacement from initial VQ")
    axes[1].plot(steps, [float(row["codebook_max_abs_drift"]) for row in rows],
                 label="max absolute state change")
    axes[1].set_title("Entire VQ state (includes EMA statistics)")
    for ax in axes:
        ax.set_xlabel("Step")
        ax.grid(alpha=.2)
        ax.legend()
    fig.tight_layout()
    fig.savefig(output_path, dpi=180)
    plt.close(fig)


def plot_finetune_losses(metrics_path, output_path):
    with metrics_path.open(newline="") as handle:
        rows = list(csv.DictReader(handle))
    steps = [int(row["step"]) for row in rows]
    input_name = {"1": "images", "3": "triplets"}.get(rows[0].get("optim_input_fragments"), "pages")
    structure_weight = float(rows[0].get("optim_structure_weight") or 1.0)
    arithmetic = "optim_weighted_arithmetic_loss" in rows[0]
    fig, axes = plt.subplots(3 if arithmetic else 2, 3, figsize=(16, 13 if arithmetic else 9))

    def plot(ax, key, label, index=0):
        data = [float(row[key]) if row.get(key) not in (None, "") else np.nan
                for row in rows]
        if not np.isfinite(data).any():
            return
        zero = np.all(np.asarray(data)[np.isfinite(data)] == 0)
        label += " (identically 0)" if zero else ""
        ax.plot(steps, data, label=label,
                linestyle="-" if index == 0 else ("--", "-.", ":")[(index - 1) % 3])

    for ax, prefix, title in (
        (axes[0, 0], "optim_ood", f"OOD optimizer batch ({input_name})"),
        (axes[0, 1], "val", f"OOD validation ({input_name})"),
        (axes[0, 2], "source_val", "Source validation (never optimized)"),
    ):
        for i, name in enumerate(("total", "recon", "structure", "commit")):
            if name == "structure" and structure_weight == 0 and prefix != "source_val":
                continue  # Raw inactive structure is shown in its own panel below.
            plot(ax, f"{prefix}_v3_{name}_loss", "V3 total" if arithmetic and name == "total" else name, i)
        ax.set_title(title)
    if input_name == "triplets":
        plot(axes[0, 1], "ood_full_page_v3_recon_loss", "full-page recon reference", 4)
    for ax, prefix, title in (
        (axes[1, 0], "optim_ood", f"Raw OOD structure (train; weight={structure_weight:g})"),
        (axes[1, 1], "val", f"Raw OOD structure (val; weight={structure_weight:g})"),
    ):
        if input_name == "images":
            domain = "val" if prefix == "optim_ood" else "source_val"
            plot(ax, f"{domain}_fixed_all_accuracy", "fixed source mapping")
            plot(ax, f"{domain}_all_accuracy", "current mapping", 1)
            ax.set_title("OOD recognition (eligible cells)" if domain == "val" else "Source recognition")
            ax.set_ylim(0, 1)
            continue
        for i, name in enumerate(("structure", "content", "style", "sample", "fragment")):
            plot(ax, f"{prefix}_v3_{name}_loss", "sum" if name == "structure" else name, i)
        ax.set_title(title)
    for i, name in enumerate(("recon", "content", "style", "sample", "fragment", "commit")):
        plot(axes[1, 2], f"optim_weighted_{name}_loss", name, i)
    axes[1, 2].set_title("Weighted optimizer components (sum = total)")
    if arithmetic:
        plot(axes[0, 0], "optim_loss", "full optimizer total", 4)
        plot(axes[1, 2], "optim_weighted_arithmetic_loss", "arithmetic (both directions)", 6)
        for i, (key, label) in enumerate((
            ("optim_pred_mse_loss", "train prediction MSE"),
            ("optim_target_mse_loss", "train target MSE"),
            ("val_pred_mse_loss", "validation MSE"),
        )):
            plot(axes[2, 0], key, label, i)
        axes[2, 0].set_title("Raw codeRecon losses (no L1 / prediction commit)")
        for i, (key, label) in enumerate((
            ("optim_ood_v3_total_loss", "V3 objective"),
            ("optim_weighted_arithmetic_loss", "arithmetic"),
            ("optim_loss", "total optimizer loss"),
        )):
            plot(axes[2, 1], key, label, i)
        axes[2, 1].set_title("V3 + arithmetic = optimizer total")
        plot(axes[2, 2], "optim_arithmetic_to_v3_grad_ratio", "weighted arithmetic / V3")
        axes[2, 2].set_title("Encoder gradient-norm ratio (sampled train batch)")
    for ax in axes.flat:
        ax.set_xlabel("Step")
        ax.grid(alpha=.2)
        if ax.get_legend_handles_labels()[0]:
            ax.legend(fontsize=8)
    fig.tight_layout()
    fig.savefig(output_path, dpi=180)
    plt.close(fig)


def plot_per_style_recognition(run_dir):
    records = [json.loads(path.read_text())
               for path in sorted((run_dir / "diagnostics").glob("step_*.json"))]
    if not records:
        return
    fig, axes = plt.subplots(1, 2, figsize=(14, 5))
    for ax, domain in zip(axes, ("ood_val", "source_val")):
        for style in records[0][domain]["per_style"]:
            ax.plot([r["step"] for r in records],
                    [r[domain]["per_style"][style]["all_accuracy"] for r in records],
                    label=style)
        ax.set_title(f"{domain}: per-style current-map recognition")
        ax.set_ylim(0, 1)
        ax.set_xlabel("Step")
        ax.grid(alpha=.2)
        ax.legend(fontsize=8, ncol=2)
    fig.tight_layout()
    fig.savefig(run_dir / "vis/per_style_recognition.png", dpi=180)
    plt.close(fig)
