from __future__ import annotations

import csv
import json
import random
import re
from pathlib import Path
from typing import Dict

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import torch


def _ensure_dir(path: Path) -> None:
    path.mkdir(parents=True, exist_ok=True)


def plot_metrics(metrics_csv: Path, output_path: Path) -> None:
    if not metrics_csv.exists():
        return
    rows = []
    with metrics_csv.open("r", encoding="utf-8") as f:
        for row in csv.DictReader(f):
            rows.append(row)
    if not rows:
        return
    steps = [int(row["step"]) for row in rows]
    panels = [
        (
            "Overall evaluation loss",
            [("train_loss", "train"), ("eval_loss", "eval")],
            None,
            1e-10,
        ),
        (
            "Addition loss components",
            [
                ("train_plus_loss", "train MSE"),
                ("eval_plus_loss", "eval MSE"),
                ("train_target_vq_ce_loss", "train hard-VQ CE"),
                ("eval_target_vq_ce_loss", "eval hard-VQ CE"),
                ("canonical_table_ce", "canonical-table CE"),
            ],
            None,
            1e-10,
        ),
        (
            "Image-triplet number accuracy",
            [
                ("train_number_accuracy", "train current map"),
                ("eval_number_accuracy", "eval current map"),
                ("train_fixed_number_accuracy", "train run-start map"),
                ("eval_fixed_number_accuracy", "eval run-start map"),
            ],
            (0.0, 1.05),
            5e-3,
        ),
        (
            "Image-triplet exact-code accuracy",
            [
                ("train_code_accuracy", "train exact code"),
                ("eval_code_accuracy", "eval exact code"),
            ],
            (0.0, 1.05),
            5e-3,
        ),
        (
            "Idealized operator accuracy",
            [
                ("train_label_majority_code_accuracy", "train LMCA"),
                ("eval_label_majority_code_accuracy", "eval LMCA"),
                ("canonical_table_accuracy", "CATA"),
                (
                    "canonical_table_min_target_probability",
                    "CATA min probability",
                ),
            ],
            (0.0, 1.05),
            5e-3,
        ),
        (
            "Weighted optimizer losses",
            [
                ("optim_weighted_v3_loss", "weighted V3"),
                ("optim_weighted_addition_loss", "weighted addition"),
            ],
            None,
            1e-10,
        ),
    ]
    fig, axes = plt.subplots(2, 3, figsize=(18, 9), sharex=True)
    for axis, (title, series, ylim, overlap_atol) in zip(
        axes.reshape(-1), panels
    ):
        plotted_values = []
        for key, label in series:
            if key not in rows[0]:
                continue
            values = _metric_values(rows, key)
            if not _has_finite(values):
                continue
            axis.plot(
                steps,
                values,
                label=label,
                linewidth=1.8,
                linestyle=_overlap_linestyle(
                    values, plotted_values, atol=overlap_atol
                ),
            )
            plotted_values.append(values)
        if not plotted_values:
            axis.set_visible(False)
            continue
        axis.set_title(title)
        axis.set_xlabel("step")
        axis.grid(True, alpha=0.25)
        if ylim is not None:
            axis.set_ylim(*ylim)
        axis.legend(fontsize=8)
    fig.tight_layout()
    fig.savefig(output_path, dpi=160)
    plt.close(fig)


def plot_loss_curves(metrics_csv: Path, output_path: Path) -> None:
    """Plot raw and weighted loss components for joint/adaptation runs."""
    if not metrics_csv.exists():
        return
    with metrics_csv.open("r", encoding="utf-8") as f:
        rows = list(csv.DictReader(f))
    if not rows:
        return
    steps = [int(row["step"]) for row in rows]
    panels = [
        (
            "V3 total loss",
            [
                ("optim_source_v3_total_loss", "train source V3 total"),
                ("source_val_v3_total_loss", "val source V3 total"),
                ("optim_v3_total_loss", "train V3 total"),
                ("eval_v3_total_loss", "val V3 total"),
            ],
        ),
        (
            "V3 reconstruction loss",
            [
                ("optim_source_v3_recon_loss", "train source recon"),
                ("source_val_v3_recon_loss", "val source recon"),
                ("optim_v3_recon_loss", "train V3 recon"),
                ("eval_v3_recon_loss", "val V3 recon"),
            ],
        ),
        (
            "V3 structure losses (train batch)",
            [
                ("optim_source_v3_structure_loss", "structure sum"),
                ("optim_source_v3_content_loss", "content"),
                ("optim_source_v3_style_loss", "style"),
                ("optim_source_v3_sample_loss", "sample"),
                ("optim_source_v3_fragment_loss", "fragment"),
                ("optim_v3_structure_loss", "structure sum"),
                ("optim_v3_content_loss", "content"),
                ("optim_v3_style_loss", "style"),
                ("optim_v3_sample_loss", "sample"),
                ("optim_v3_fragment_loss", "fragment"),
            ],
        ),
        (
            "V3 structure losses (validation)",
            [
                ("source_val_v3_structure_loss", "structure sum"),
                ("source_val_v3_content_loss", "content"),
                ("source_val_v3_style_loss", "style"),
                ("source_val_v3_sample_loss", "sample"),
                ("source_val_v3_fragment_loss", "fragment"),
                ("eval_v3_structure_loss", "structure sum"),
                ("eval_v3_content_loss", "content"),
                ("eval_v3_style_loss", "style"),
                ("eval_v3_sample_loss", "sample"),
                ("eval_v3_fragment_loss", "fragment"),
            ],
        ),
        (
            "V3 commitment loss",
            [
                ("optim_source_v3_commit_loss", "train commitment"),
                ("source_val_v3_commit_loss", "val commitment"),
                ("optim_v3_commit_loss", "train commitment"),
                ("eval_v3_commit_loss", "val commitment"),
            ],
        ),
        (
            "Addition code-prediction loss",
            [
                ("optim_pred_direction_loss", "train prediction direction"),
                ("optim_target_direction_loss", "train target direction"),
                ("val_pred_direction_objective", "val prediction direction"),
                ("optim_target_vq_ce_loss", "train hard-VQ CE"),
                ("val_target_vq_ce_loss", "OOD val hard-VQ CE"),
                ("train_target_vq_ce_loss", "train-set hard-VQ CE"),
                ("eval_target_vq_ce_loss", "val hard-VQ CE"),
            ],
        ),
        (
            "Prediction commitment (raw)",
            [
                ("optim_pred_commit_loss", "train codeRecon commitment"),
                ("val_pred_commit_loss", "OOD val commitment"),
            ],
        ),
        (
            "Source V3 rank regularization",
            [
                ("optim_source_v3_rank_loss", "train rank loss"),
                ("source_val_v3_rank_loss", "val rank loss"),
            ],
        ),
        (
            "Addition-triplet self-reconstruction",
            [
                ("optim_triplet_self_recon_loss", "train batch"),
                ("train_triplet_self_recon_loss", "train set"),
                ("eval_triplet_self_recon_loss", "val set"),
                ("val_triplet_self_recon_loss", "OOD val"),
            ],
        ),
        (
            "OOD triplet V3 structure",
            [
                ("optim_triplet_v3_structure_loss", "train structure sum"),
                ("optim_triplet_v3_content_loss", "train content"),
                ("optim_triplet_v3_style_loss", "train style"),
                ("optim_triplet_v3_sample_loss", "train sample"),
                ("optim_triplet_v3_fragment_loss", "train fragment"),
                ("val_triplet_v3_structure_loss", "val structure sum"),
                ("val_triplet_v3_content_loss", "val content"),
                ("val_triplet_v3_style_loss", "val style"),
                ("val_triplet_v3_sample_loss", "val sample"),
                ("val_triplet_v3_fragment_loss", "val fragment"),
            ],
        ),
        (
            "Weighted optimizer components",
            [
                ("optim_weighted_source_v3_loss", "weighted source V3"),
                ("optim_weighted_v3_loss", "weighted V3"),
                ("optim_weighted_addition_loss", "weighted code prediction"),
                ("optim_weighted_arithmetic_loss", "weighted code prediction"),
                (
                    "optim_weighted_triplet_self_recon_loss",
                    "weighted triplet recon",
                ),
                (
                    "optim_weighted_triplet_v3_structure_loss",
                    "weighted triplet V3 structure",
                ),
            ],
        ),
        (
            "Total optimizer loss",
            [("optim_loss", "total")],
        ),
    ]
    ncols = 3
    nrows = int(np.ceil(len(panels) / ncols))
    fig, axes = plt.subplots(nrows, ncols, figsize=(18, 4.3 * nrows), sharex=True)
    any_plotted = False
    triplet_structure_active = _series_is_nonzero(
        rows, "optim_weighted_triplet_v3_structure_loss"
    )
    for axis, (title, series) in zip(axes.reshape(-1), panels):
        panel_plotted = False
        plotted_values = []
        for key, label in series:
            if key not in rows[0]:
                continue
            metric = _metric_values(rows, key)
            array = np.asarray(metric, dtype=float)
            finite = array[np.isfinite(array)]
            if not finite.size:
                continue
            identically_zero = not np.any(np.abs(finite) > 1e-12)
            is_triplet_structure_component = (
                key.startswith("optim_triplet_v3_")
                or key.startswith("val_triplet_v3_")
            )
            if identically_zero and (
                "triplet_self_recon" in key
                or (is_triplet_structure_component and not triplet_structure_active)
            ):
                continue
            if identically_zero and is_triplet_structure_component:
                label = f"{label} (identically 0)"
            plot_steps, plot_values = _finite_metric_points(steps, metric)
            axis.plot(
                plot_steps,
                plot_values,
                linewidth=1.8,
                linestyle=_overlap_linestyle(
                    metric, plotted_values, atol=1e-10
                ),
                label=label,
            )
            plotted_values.append(metric)
            panel_plotted = True
            any_plotted = True
        axis.set_title(title)
        axis.set_xlabel("step")
        axis.set_ylabel("loss")
        axis.grid(True, alpha=0.25)
        if panel_plotted:
            axis.legend(fontsize=8)
        else:
            axis.set_visible(False)
    for axis in axes.reshape(-1)[len(panels):]:
        axis.set_visible(False)
    if any_plotted:
        fig.tight_layout()
        fig.savefig(output_path, dpi=180)
    plt.close(fig)


def _series_is_nonzero(rows: list[dict], key: str, atol: float = 1e-12) -> bool:
    if not rows or key not in rows[0]:
        return False
    values = np.asarray(_metric_values(rows, key), dtype=float)
    finite = values[np.isfinite(values)]
    return bool(finite.size and np.any(np.abs(finite) > atol))


def _metric_values(rows: list[dict], key: str) -> list[float]:
    values = []
    for row in rows:
        value = row.get(key)
        if value in {None, "", "None", "nan", "NaN"}:
            values.append(float("nan"))
            continue
        try:
            values.append(float(value))
        except ValueError:
            values.append(float("nan"))
    return values


def _has_finite(values: list[float]) -> bool:
    return bool(np.isfinite(np.asarray(values, dtype=float)).any())


def _finite_metric_points(
    steps: list[int], values: list[float]
) -> tuple[np.ndarray, np.ndarray]:
    step_array = np.asarray(steps, dtype=int)
    value_array = np.asarray(values, dtype=float)
    finite = np.isfinite(value_array)
    return step_array[finite], value_array[finite]


def _overlap_linestyle(
    values: list[float],
    previously_plotted: list[list[float]],
    *,
    atol: float,
) -> str:
    """Use a non-solid style when a later series visually overlaps an earlier one."""
    current = np.asarray(values, dtype=float)
    overlap_count = 0
    for previous_values in previously_plotted:
        previous = np.asarray(previous_values, dtype=float)
        current_finite = np.isfinite(current)
        previous_finite = np.isfinite(previous)
        if not np.array_equal(current_finite, previous_finite):
            continue
        if not current_finite.any():
            continue
        if np.allclose(
            current[current_finite],
            previous[previous_finite],
            rtol=1e-5,
            atol=atol,
        ):
            overlap_count += 1
    if overlap_count == 0:
        return "-"
    dashed_styles = ("--", ":", "-.")
    return dashed_styles[(overlap_count - 1) % len(dashed_styles)]


def _prepend_v3_baseline_row(metrics_csv: Path, rows: list[dict]) -> list[dict]:
    if not rows or any(str(row.get("step")) == "0" for row in rows):
        return rows
    baseline_path = metrics_csv.parent / "v3_diagnostics_step_0.json"
    if not baseline_path.is_file():
        return rows
    try:
        summary = json.loads(baseline_path.read_text(encoding="utf-8"))["summary"]
    except (KeyError, TypeError, ValueError, json.JSONDecodeError):
        return rows
    baseline = {key: None for key in rows[0]}
    baseline["step"] = 0
    for key in baseline:
        if key.startswith("v3_diag_"):
            baseline[key] = summary.get(key.removeprefix("v3_diag_"))
    baseline["v3_diag_ran"] = True
    return [baseline, *rows]


def plot_v3_diagnostics(metrics_csv: Path, output_path: Path) -> None:
    if not metrics_csv.exists():
        return
    with metrics_csv.open("r", encoding="utf-8") as f:
        rows = list(csv.DictReader(f))
    if not rows or "v3_diag_one_to_one_score" not in rows[0]:
        return
    rows = _prepend_v3_baseline_row(metrics_csv, rows)
    steps = [int(row["step"]) for row in rows]
    panels = [
        (
            "A-Z semantic assignment",
            [
                ("v3_diag_oracle_one_to_one_accuracy", "Hungarian one-to-one"),
                ("v3_diag_macro_atom_purity", "macro atom purity"),
                ("v3_diag_codebook_purity", "codebook purity"),
                ("v3_diag_one_to_one_score", "one-to-one score"),
                ("mlccr_21", "MLCCR A-U"),
                ("mlccr_26", "MLCCR A-Z"),
            ],
            (0, 1.05),
        ),
        (
            "Code usage",
            [
                ("v3_diag_active_codes", "active codes"),
                ("v3_diag_usage_perplexity", "usage perplexity"),
                ("v3_diag_dominant_label_coverage", "dominant-label coverage"),
            ],
            (0, None),
        ),
        (
            "Identity and style stability",
            [
                ("v3_diag_assignment_agreement", "assignment agreement"),
                ("v3_mapping_majority_agreement", "majority-map agreement"),
                ("v3_mapping_majority_agreement_au", "A-U map agreement"),
                ("v3_diag_content_style_leakage_over_chance", "style leakage"),
            ],
            (0, 1.05),
        ),
        (
            "Codebook drift",
            [
                ("v3_diag_codebook_l2_from_init", "codebook L2 from init"),
                ("optim_codebook_l2_from_init", "optimizer codebook L2"),
            ],
            None,
        ),
        (
            "Encoder gradient balance",
            [
                ("optim_v3_encoder_grad_norm", "V3 objective"),
                ("optim_prediction_encoder_grad_norm", "a/b prediction"),
                ("optim_target_encoder_grad_norm", "c target"),
                ("optim_arithmetic_encoder_grad_norm", "total arithmetic"),
            ],
            None,
        ),
        (
            "Gradient ratio and learning rates",
            [
                ("optim_arithmetic_to_v3_encoder_grad_ratio", "arithmetic / V3 grad"),
                ("optim_arithmetic_encoder_grad_scale", "encoder grad scale"),
                ("optim_addition_lr", "plus LR"),
                ("optim_v3_lr", "V3 LR"),
            ],
            None,
        ),
    ]
    fig, axes = plt.subplots(3, 2, figsize=(14, 12), sharex=True)
    axes = axes.reshape(-1)
    line_styles = {
        "v3_diag_oracle_one_to_one_accuracy": {
            "linestyle": (0, (6, 3)),
            "linewidth": 2.8,
            "zorder": 6,
        },
        "v3_diag_codebook_purity": {
            "linestyle": ":",
            "linewidth": 3.0,
            "zorder": 5,
        },
    }
    any_plotted = False
    for panel_idx, (ax, (title, series, ylim)) in enumerate(zip(axes, panels)):
        has_series = False
        for key, label in series:
            if key not in rows[0]:
                continue
            values = _metric_values(rows, key)
            if not _has_finite(values):
                continue
            plot_steps, plot_values = _finite_metric_points(steps, values)
            line_kwargs = {"linewidth": 1.8, "label": label}
            line_kwargs.update(line_styles.get(key, {}))
            if panel_idx >= 3:
                line_kwargs.update({"marker": "o", "markersize": 4})
            ax.plot(plot_steps, plot_values, **line_kwargs)
            any_plotted = True
            has_series = True
        ax.set_title(title)
        ax.set_ylabel("value")
        if ylim is not None:
            ax.set_ylim(*ylim)
        if title in {"Encoder gradient balance", "Gradient ratio and learning rates"}:
            ax.set_yscale("log")
        ax.grid(True, alpha=0.25)
        if has_series:
            ax.legend(fontsize=8)
    for ax in axes[-2:]:
        ax.set_xlabel("step")
    if any_plotted:
        fig.tight_layout()
        fig.savefig(output_path, dpi=160)
    plt.close(fig)


def plot_heatmap(matrix: np.ndarray, output_path: Path, title: str, total: np.ndarray | None = None) -> None:
    fig, ax = plt.subplots(figsize=(7, 6))
    missing = ~np.isfinite(matrix)
    if total is not None:
        missing |= np.asarray(total) <= 0
    masked = np.ma.array(matrix, mask=missing)
    cmap = plt.get_cmap("viridis").copy()
    cmap.set_bad(color="#f4f4f4")
    im = ax.imshow(masked, vmin=0, vmax=1, cmap=cmap)
    valid_count = int(np.size(matrix) - np.count_nonzero(missing))
    sample_note = ""
    if total is not None and valid_count:
        counts = np.asarray(total)[~missing]
        min_count = int(np.min(counts))
        max_count = int(np.max(counts))
        sample_note = (
            f"; n/pair={min_count}"
            if min_count == max_count
            else f"; n/pair={min_count}-{max_count}"
        )
    ax.set_title(f"{title} ({valid_count} pairs{sample_note}; blank = absent)")
    ax.set_xlabel("b")
    ax.set_ylabel("a")
    tick_stride = 1 if matrix.shape[0] <= 16 else 2
    ax.set_xticks(range(0, matrix.shape[1], tick_stride))
    ax.set_yticks(range(0, matrix.shape[0], tick_stride))
    ax.set_xticks(np.arange(-0.5, matrix.shape[1], 1), minor=True)
    ax.set_yticks(np.arange(-0.5, matrix.shape[0], 1), minor=True)
    ax.grid(which="minor", color="white", linewidth=0.3)
    ax.tick_params(which="minor", bottom=False, left=False)
    fig.colorbar(im, ax=ax, fraction=0.046, pad=0.04)
    fig.tight_layout()
    fig.savefig(output_path, dpi=160)
    plt.close(fig)


def plot_confusion(matrix: np.ndarray, output_path: Path) -> None:
    fig, ax = plt.subplots(figsize=(7, 6))
    im = ax.imshow(matrix, cmap="magma")
    ax.set_title("Target vs predicted number")
    ax.set_xlabel("predicted")
    ax.set_ylabel("target")
    tick_stride = 1 if matrix.shape[0] <= 16 else 2
    ax.set_xticks(range(0, matrix.shape[1], tick_stride))
    ax.set_yticks(range(0, matrix.shape[0], tick_stride))
    fig.colorbar(im, ax=ax, fraction=0.046, pad=0.04)
    fig.tight_layout()
    fig.savefig(output_path, dpi=160)
    plt.close(fig)


def _triplet_grid_step(path: Path) -> int:
    match = re.fullmatch(r"triplet_grid_step_(\d+)\.png", path.name)
    if match is None:
        return -1
    return int(match.group(1))


def prune_triplet_grids(vis_dir: Path, keep_last: int) -> None:
    keep_last = int(keep_last)
    if keep_last <= 0:
        return
    paths = [path for path in vis_dir.glob("triplet_grid_step_*.png") if _triplet_grid_step(path) >= 0]
    paths.sort(key=_triplet_grid_step)
    for path in paths[:-keep_last]:
        path.unlink(missing_ok=True)
        path.with_suffix(".json").unlink(missing_ok=True)


def _to_image(tensor: torch.Tensor) -> np.ndarray:
    tensor = tensor.detach().cpu().clamp(-1, 1)
    tensor = (tensor + 1.0) / 2.0
    return tensor.permute(1, 2, 0).numpy()


@torch.no_grad()
def save_triplet_grid(
    addition_model,
    v3_wrapper,
    loader,
    output_path: Path,
    num_examples: int,
    sample_seed: int,
    step: int,
    source_name: str = "eval/test",
    code_to_number: dict[int, int] | None = None,
) -> None:
    dataset = getattr(loader, "dataset", None)
    if dataset is not None and len(dataset) > 0:
        rng = random.Random(int(sample_seed) + int(step) * 1009)
        count = min(int(num_examples), len(dataset))
        indices = rng.sample(range(len(dataset)), count)
        examples = [dataset[index] for index in indices]
        images = torch.stack([example["images"] for example in examples], dim=0)
        numbers = torch.stack([example["numbers"] for example in examples], dim=0)
    else:
        batch = next(iter(loader))
        images = batch["images"][:num_examples]
        numbers = batch["numbers"][:num_examples]
    images = images.to(v3_wrapper.device)
    if addition_model.uses_native_vq:
        _, emb_s, _, content_vq, _, _ = v3_wrapper.encode_and_quantize_native(images)
        _, pred_native_vq, pred_indices, _ = addition_model.plus_content(
            v3_wrapper, content_vq[:, 0], content_vq[:, 1]
        )
        pred_decoder_vq = v3_wrapper.lift_native_vq(pred_native_vq)
    else:
        _, emb_s, content_vq, _, _ = v3_wrapper.encode_and_quantize(images)
        _, pred_decoder_vq, pred_indices, _ = addition_model.plus_content(
            v3_wrapper, content_vq[:, 0], content_vq[:, 1]
        )
    pred_imgs = v3_wrapper.decode_for_vis(
        pred_decoder_vq.unsqueeze(1), emb_s[:, 2:3]
    )[:, 0]

    rows = images.size(0)
    fig, axes = plt.subplots(rows, 4, figsize=(8, max(2, rows * 1.5)))
    if rows == 1:
        axes = np.expand_dims(axes, axis=0)
    headers = ["a", "b", "target c", "pred c"]
    for col, header in enumerate(headers):
        axes[0, col].set_title(header)
    fig.suptitle(f"Random {source_name} triplets at step {step}", y=0.995)
    annotations = []
    for row in range(rows):
        row_imgs = [images[row, 0], images[row, 1], images[row, 2], pred_imgs[row]]
        for col, img in enumerate(row_imgs):
            axes[row, col].imshow(_to_image(img))
            axes[row, col].axis("off")
        equation = f"{int(numbers[row, 0])}+{int(numbers[row, 1])}={int(numbers[row, 2])}"
        axes[row, 0].text(
            -0.08, 0.5, equation, transform=axes[row, 0].transAxes,
            ha="right", va="center", fontsize=10,
        )
        code = int(pred_indices.reshape(-1)[row])
        mapped_number = None if code_to_number is None else code_to_number.get(code)
        annotation = f"code {code} -> {mapped_number if mapped_number is not None else '?'}"
        axes[row, 3].text(
            0.5, -0.04, annotation, transform=axes[row, 3].transAxes,
            ha="center", va="top", fontsize=10,
        )
        annotations.append({
            "numbers": [int(value) for value in numbers[row].tolist()],
            "predicted_code": code,
            "mapped_number": mapped_number,
        })
    fig.tight_layout(rect=(0, 0, 1, 0.975))
    fig.savefig(output_path, dpi=160)
    plt.close(fig)
    output_path.with_suffix(".json").write_text(
        json.dumps({"step": step, "source": source_name, "examples": annotations}, indent=2),
        encoding="utf-8",
    )


def write_visuals(
    run_dir: Path,
    metrics_csv: Path,
    train_eval: Dict[str, object],
    eval_eval: Dict[str, object],
    addition_model,
    v3_wrapper,
    eval_loader,
    step: int,
    num_examples: int,
    sample_seed: int,
    triplet_grid_keep_last: int = 3,
    code_to_number: dict[int, int] | None = None,
    render_examples: bool = True,
    artifact_tag: str | None = None,
) -> None:
    vis_dir = run_dir / "vis"
    _ensure_dir(vis_dir)
    if artifact_tag is None:
        plot_metrics(metrics_csv, vis_dir / "metrics.png")
        plot_loss_curves(metrics_csv, vis_dir / "loss_curves.png")
        plot_v3_diagnostics(metrics_csv, vis_dir / "v3_diagnostics.png")
    if not render_examples:
        return
    suffix = "" if artifact_tag is None else f"_{artifact_tag}"
    plot_heatmap(
        train_eval["heatmap"],
        vis_dir / f"train_addition_heatmap{suffix}.png",
        "Train addition accuracy",
        total=train_eval.get("heatmap_total"),
    )
    plot_heatmap(
        eval_eval["heatmap"],
        vis_dir / f"eval_addition_heatmap{suffix}.png",
        "Eval addition accuracy",
        total=eval_eval.get("heatmap_total"),
    )
    plot_confusion(eval_eval["confusion"], vis_dir / f"eval_confusion{suffix}.png")
    if artifact_tag is None:
        plot_confusion(eval_eval["confusion"], vis_dir / f"eval_confusion_step_{step}.png")
    save_triplet_grid(
        addition_model=addition_model,
        v3_wrapper=v3_wrapper,
        loader=eval_loader,
        output_path=vis_dir / f"triplet_grid_{artifact_tag or f'step_{step}'}.png",
        num_examples=num_examples,
        sample_seed=sample_seed,
        step=step,
        source_name="eval/test" if artifact_tag is None else f"eval/test {artifact_tag}",
        code_to_number=code_to_number,
    )
    prune_triplet_grids(vis_dir, keep_last=triplet_grid_keep_last)
