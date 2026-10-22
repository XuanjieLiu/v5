from __future__ import annotations

import json
import random
from pathlib import Path
from typing import Mapping, Sequence

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import torch

from .data import V3PageDataset, enumerate_int_triplets, normalize_content_symbols
from .v3_wrapper import prepend_sys_path


def adaptation_visual_tag(
    *,
    kind: str,
    step: int | None = None,
) -> str:
    if kind == "baseline":
        return "baseline"
    if step is None or int(step) < 0:
        raise ValueError(f"{kind} adaptation visual requires a non-negative step.")
    if kind == "periodic":
        return f"step_{int(step):08d}"
    if kind == "best":
        return f"best_step_{int(step):08d}"
    if kind == "final":
        return f"final_step_{int(step):08d}"
    raise ValueError(f"Unknown adaptation visual kind: {kind!r}")


def should_write_periodic_visual(
    step: int,
    *,
    interval: int,
    max_steps: int,
) -> bool:
    interval = int(interval)
    return (
        interval > 0
        and (int(step) % interval == 0 or int(step) == int(max_steps))
    )


def confusion_matching_rate(confusion: Sequence[Sequence[int]]) -> float:
    matrix = np.asarray(confusion, dtype=np.int64)
    if matrix.ndim != 2 or matrix.shape[0] != matrix.shape[1]:
        raise ValueError(f"Code-match confusion must be square, got {matrix.shape}.")
    return float(np.trace(matrix) / max(int(matrix.sum()), 1))


def _to_image(tensor: torch.Tensor) -> np.ndarray:
    image = tensor.detach().float().cpu().clamp(-1, 1)
    return image.mul(0.5).add(0.5).permute(1, 2, 0).numpy()


def _observed_style_names(dataset: V3PageDataset, max_styles: int) -> list[str]:
    observed = sorted({record.style for record in dataset.page_index.records})
    if int(max_styles) > 0:
        observed = observed[: int(max_styles)]
    if not observed:
        raise ValueError("Adaptation visualization data contains no styles.")
    return observed


def _fixed_style_pages(
    data_dir: str | Path,
    *,
    content_symbols: str,
    fragment_len: int,
    max_styles: int,
) -> tuple[torch.Tensor, torch.Tensor, list[str], list[str]]:
    symbols = normalize_content_symbols(content_symbols)
    dataset = V3PageDataset(
        data_dir,
        fragment_len=int(fragment_len),
        n_fragments=len(symbols),
        deterministic=True,
        sample_seed=0,
        content_symbols=symbols,
    )
    styles = _observed_style_names(dataset, max_styles)
    selected: list[int] = []
    paths: list[str] = []
    for style in styles:
        candidates = sorted(
            (
                (str(record.path.resolve()), index)
                for index, record in enumerate(dataset.page_index.records)
                if record.style == style
            ),
            key=lambda item: item[0],
        )
        if not candidates:
            raise ValueError(f"No adaptation visualization page for style {style!r}.")
        path, index = candidates[0]
        paths.append(path)
        selected.append(index)
    examples = [dataset[index] for index in selected]
    return (
        torch.stack([example["images"] for example in examples]),
        torch.stack([example["content_labels"] for example in examples]),
        styles,
        paths,
    )


@torch.no_grad()
def _encode_visual_pages(v3, images: torch.Tensor) -> dict[str, torch.Tensor]:
    was_training = v3.model.training
    v3.model.eval()
    device_images = images.to(v3.device)
    _, style, content_vq, indices, _ = v3.encode_and_quantize(
        device_images,
        freeze_codebook=True,
    )
    reconstructions = v3.reconstruct(content_vq, style)
    v3.model.train(was_training)
    return {
        "images": device_images.detach().cpu(),
        "style": style.detach(),
        "content_vq": content_vq.detach(),
        "indices": indices.detach().cpu(),
        "reconstructions": reconstructions.detach().cpu(),
    }


def _position_by_label(labels: torch.Tensor, label_count: int) -> dict[int, int]:
    result = {int(label): index for index, label in enumerate(labels.tolist())}
    missing = sorted(set(range(label_count)).difference(result))
    if missing:
        raise ValueError(f"Visualization page is missing labels: {missing}")
    return result


def foreground_visual_metrics(v3, encoded, styles):
    """Reuse VVI's input-derived mask protocol on fixed visualization pages."""
    with prepend_sys_path(v3.v3_root):
        from utils.foreground_color import ForegroundColorAccumulator

    originals = encoded["images"]
    accumulator = ForegroundColorAccumulator(styles)
    style_ids = torch.arange(len(styles), device=originals.device)[:, None].expand(
        -1, originals.size(1)
    )
    accumulator.update(originals, encoded["reconstructions"], style_ids)
    return accumulator.result()


def _plot_foreground_history(vis_dir):
    records = []
    for path in vis_dir.glob("ood_visuals_*.json"):
        record = json.loads(path.read_text())
        if "foreground_color" not in record:
            continue
        tag = record["tag"]
        step = 0 if tag == "baseline" else int(tag.rsplit("_", 1)[1])
        records.append((step, tag.startswith("best_"), record["foreground_color"]))
    records.sort(key=lambda value: value[0])
    regular = [r for r in records if not r[1]]
    if not regular:
        return
    fig, axes = plt.subplots(1, 2, figsize=(14, 5))
    for ax, metric in zip(axes, ("foreground_rgb_mae", "foreground_chroma_rmse")):
        styles = list(regular[0][2]["per_style"])
        for i, style in enumerate([None] + styles):
            color = "black" if style is None else plt.get_cmap("tab10")((i - 1) % 10)
            get_value = lambda item: (item if style is None else item["per_style"][style])[metric]
            ax.plot([r[0] for r in regular], [get_value(r[2]) for r in regular],
                    label=style or "all", color=color, linewidth=2 if style is None else 1,
                    linestyle="-" if style is None else "--")
            for step, is_best, metrics in records:
                if is_best:
                    ax.scatter(step, get_value(metrics), color=color, marker="*", s=75, zorder=5)
        ax.set_title(metric + " (lower is better)")
        ax.set_xlabel("adaptation step")
        ax.grid(alpha=.2)
        ax.legend(fontsize=8, ncol=3)
    fig.suptitle("Fixed OOD example pages; input-estimated foreground; stars = loss-selected best")
    fig.tight_layout()
    fig.savefig(vis_dir / "ood_foreground_color_curves.png", dpi=180)
    plt.close(fig)


def _plot_reconstruction(
    *,
    encoded: Mapping[str, torch.Tensor],
    labels: torch.Tensor,
    styles: Sequence[str],
    symbols: str,
    code_to_label: Mapping[int, int],
    output_path: Path,
    state_label: str,
    domain: str = "ood",
) -> dict:
    n_labels = len(symbols)
    fig, axes = plt.subplots(
        n_labels,
        len(styles) * 2,
        figsize=(len(styles) * 2.0, max(8.0, n_labels * 1.15)),
        squeeze=False,
    )
    cell_rows = []
    mse_values = []
    for style_idx, style in enumerate(styles):
        positions = _position_by_label(labels[style_idx], n_labels)
        for label, symbol in enumerate(symbols):
            position = positions[label]
            original = encoded["images"][style_idx, position]
            reconstruction = encoded["reconstructions"][style_idx, position]
            code = int(encoded["indices"][style_idx, position])
            mapped_label = code_to_label.get(code)
            mapped_symbol = (
                symbols[mapped_label]
                if mapped_label is not None and 0 <= mapped_label < n_labels
                else "?"
            )
            correct = mapped_label == label
            mse = float(torch.nn.functional.mse_loss(reconstruction, original).item())
            mse_values.append(mse)
            original_axis = axes[label, style_idx * 2]
            recon_axis = axes[label, style_idx * 2 + 1]
            original_axis.imshow(_to_image(original))
            recon_axis.imshow(_to_image(reconstruction))
            original_axis.axis("off")
            recon_axis.axis("off")
            recon_axis.text(
                0.02,
                0.98,
                f"q{code:02d}->{mapped_symbol}",
                transform=recon_axis.transAxes,
                ha="left",
                va="top",
                fontsize=6.5,
                color="#166534" if correct else "#b91c1c",
                bbox={
                    "facecolor": "white",
                    "edgecolor": "none",
                    "alpha": 0.92,
                    "pad": 1.0,
                },
            )
            if style_idx == 0:
                original_axis.text(
                    -0.12,
                    0.5,
                    symbol,
                    transform=original_axis.transAxes,
                    ha="right",
                    va="center",
                    fontsize=9,
                    fontweight="bold",
                )
            if label == 0:
                original_axis.set_title(f"{style}\noriginal", fontsize=8)
                recon_axis.set_title(f"{style}\nrecon", fontsize=8)
            cell_rows.append(
                {
                    "style": style,
                    "label": label,
                    "symbol": symbol,
                    "position": position,
                    "code": code,
                    "mapped_symbol": mapped_symbol,
                    "mapping_correct": correct,
                    "reconstruction_mse": mse,
                }
            )
    mean_mse = float(np.mean(mse_values))
    fig.suptitle(
        f"{domain.upper()} style reconstruction | {state_label}\n"
        f"current source-majority code labels | mean MSE={mean_mse:.5f}",
        fontsize=12,
        y=0.995,
    )
    header_margin = min(0.31, 1.0 / fig.get_figheight())
    fig.subplots_adjust(
        left=0.035,
        right=0.997,
        bottom=0.005,
        top=1 - header_margin,
        wspace=0.02,
        hspace=0.06,
    )
    fig.savefig(output_path, dpi=180, facecolor="white")
    plt.close(fig)
    return {"mean_mse": mean_mse, "cells": cell_rows}


@torch.no_grad()
def _plot_addition(
    *,
    v3,
    addition_model,
    encoded: Mapping[str, torch.Tensor],
    labels: torch.Tensor,
    styles: Sequence[str],
    symbols: str,
    number_min: int,
    number_max: int,
    code_to_label: Mapping[int, int],
    output_path: Path,
    state_label: str,
    num_examples: int,
    sample_seed: int,
) -> dict:
    triplets = enumerate_int_triplets(number_min, number_max)
    count = min(max(int(num_examples), 1), len(triplets))
    rng = random.Random(int(sample_seed))
    sampled_triplets = rng.sample(triplets, count)
    style_indices = [rng.randrange(len(styles)) for _ in range(count)]
    page_content = encoded["content_vq"]
    page_style = encoded["style"]
    page_images = encoded["images"]
    content_rows = []
    target_styles = []
    row_images = []
    rows = []
    for row, (triplet, style_idx) in enumerate(zip(sampled_triplets, style_indices)):
        positions = _position_by_label(labels[style_idx], len(symbols))
        a, b, c = triplet
        content_rows.append(
            torch.stack(
                [
                    page_content[style_idx, positions[a]],
                    page_content[style_idx, positions[b]],
                ]
            )
        )
        target_styles.append(page_style[style_idx, positions[c]])
        row_images.append(
            torch.stack(
                [
                    page_images[style_idx, positions[a]],
                    page_images[style_idx, positions[b]],
                    page_images[style_idx, positions[c]],
                ]
            )
        )
        rows.append(
            {
                "row": row,
                "style": styles[style_idx],
                "a": a,
                "b": b,
                "c": c,
            }
        )
    content_batch = torch.stack(content_rows).to(v3.device)
    style_batch = torch.stack(target_styles).to(v3.device)
    raw_pred, pred_vq, pred_indices, _ = addition_model.plus_content(
        v3,
        content_batch[:, 0],
        content_batch[:, 1],
        freeze_codebook=True,
    )
    pred_images = v3.reconstruct(pred_vq.unsqueeze(1), style_batch.unsqueeze(1))[:, 0]
    pred_indices = pred_indices.reshape(-1).detach().cpu()
    row_images = torch.stack(row_images)
    mapped_correct = 0
    exact_correct = 0
    fig, axes = plt.subplots(count, 4, figsize=(8.5, max(2.5, count * 1.55)), squeeze=False)
    headers = ("a", "b", "target c", "predicted c")
    for col, header in enumerate(headers):
        axes[0, col].set_title(header, fontsize=9)
    for row, metadata in enumerate(rows):
        pred_code = int(pred_indices[row])
        target_code = int(
            encoded["indices"][
                style_indices[row],
                _position_by_label(labels[style_indices[row]], len(symbols))[
                    metadata["c"]
                ],
            ]
        )
        mapped_label = code_to_label.get(pred_code)
        mapped_symbol = (
            symbols[mapped_label]
            if mapped_label is not None and 0 <= mapped_label < len(symbols)
            else "?"
        )
        mapped_ok = mapped_label == metadata["c"]
        exact_ok = pred_code == target_code
        mapped_correct += int(mapped_ok)
        exact_correct += int(exact_ok)
        for col, image in enumerate(
            (
                row_images[row, 0],
                row_images[row, 1],
                row_images[row, 2],
                pred_images[row].detach().cpu(),
            )
        ):
            axes[row, col].imshow(_to_image(image))
            axes[row, col].axis("off")
        axes[row, 0].set_ylabel(
            f"{symbols[metadata['a']]}+{symbols[metadata['b']]}={symbols[metadata['c']]}\n"
            f"{metadata['style']}",
            rotation=0,
            labelpad=42,
            va="center",
            fontsize=8,
        )
        axes[row, 3].text(
            0.02,
            0.98,
            f"q{pred_code:02d}->{mapped_symbol}",
            transform=axes[row, 3].transAxes,
            ha="left",
            va="top",
            fontsize=8,
            color="#166534" if mapped_ok else "#b91c1c",
            bbox={"facecolor": "white", "edgecolor": "none", "alpha": 0.92, "pad": 1.0},
        )
        metadata.update(
            {
                "predicted_code": pred_code,
                "target_code": target_code,
                "predicted_symbol": mapped_symbol,
                "mapped_correct": mapped_ok,
                "exact_code_correct": exact_ok,
            }
        )
    mapped_accuracy = mapped_correct / count
    exact_accuracy = exact_correct / count
    fig.suptitle(
        f"OOD style addition | {state_label}\n"
        f"fixed examples: current-map={mapped_accuracy:.3f}, exact-code={exact_accuracy:.3f}",
        fontsize=11,
        y=0.998,
    )
    fig.tight_layout(rect=(0, 0, 1, 0.96))
    fig.savefig(output_path, dpi=180, facecolor="white")
    plt.close(fig)
    return {
        "mapped_accuracy": mapped_accuracy,
        "exact_code_accuracy": exact_accuracy,
        "examples": rows,
    }


def _plot_code_match(
    *,
    confusion: Sequence[Sequence[int]],
    symbols: str,
    output_path: Path,
    state_label: str,
    mapping_label: str,
    domain: str = "ood",
) -> dict:
    matrix = np.asarray(confusion, dtype=np.int64)
    if matrix.shape != (len(symbols), len(symbols)):
        raise ValueError(
            f"Code-match confusion shape {matrix.shape} does not match "
            f"{len(symbols)} content symbols."
        )
    matching_rate = confusion_matching_rate(matrix)
    row_totals = matrix.sum(axis=1, keepdims=True)
    rates = np.divide(
        matrix,
        row_totals,
        out=np.zeros_like(matrix, dtype=np.float64),
        where=row_totals > 0,
    )
    fig, ax = plt.subplots(figsize=(8.6, 7.6))
    image = ax.imshow(rates, cmap="Blues", vmin=0.0, vmax=1.0, interpolation="nearest")
    ax.set_title(
        f"{domain.upper()} style code match | {state_label} | {mapping_label}\n"
        f"matching rate={matching_rate:.4f}",
        fontsize=12,
    )
    ax.set_xlabel("Matched content symbol")
    ax.set_ylabel("True content symbol")
    ax.set_xticks(range(len(symbols)), list(symbols), fontsize=8)
    ax.set_yticks(range(len(symbols)), list(symbols), fontsize=8)
    if len(symbols) <= 16:
        for row in range(len(symbols)):
            for col in range(len(symbols)):
                value = rates[row, col]
                if value > 0.0:
                    ax.text(
                        col,
                        row,
                        f"{value:.2f}",
                        ha="center",
                        va="center",
                        fontsize=6.5,
                        color="white" if value >= 0.55 else "#1f2937",
                    )
    fig.colorbar(image, ax=ax, fraction=0.046, pad=0.04, label="row accuracy")
    fig.tight_layout()
    fig.savefig(output_path, dpi=180, facecolor="white")
    plt.close(fig)
    return {
        "matching_rate": matching_rate,
        "confusion": matrix.tolist(),
        "row_normalized_confusion": rates.tolist(),
    }


@torch.no_grad()
def write_adaptation_visual_bundle(
    *,
    v3,
    addition_model,
    config: Mapping,
    run_dir: str | Path,
    tag: str,
    state_label: str,
    current_source_mapping: Mapping,
    recognition: Mapping,
    domain: str = "ood",
) -> dict:
    if domain not in {"ood", "source"}:
        raise ValueError("Visual domain must be ood or source.")
    run_dir = Path(run_dir)
    vis_dir = run_dir / "vis"
    vis_dir.mkdir(parents=True, exist_ok=True)
    symbols = normalize_content_symbols(config.get("content_symbols"))
    data_dir = Path(
        str(config.get("adaptation_visual_data_dir") or config["ood_val_dir"])
    ).resolve()
    images, labels, styles, page_paths = _fixed_style_pages(
        data_dir,
        content_symbols=symbols,
        fragment_len=int(config["fragment_len"]),
        max_styles=int(config.get("adaptation_visual_max_styles", 8)),
    )
    encoded = _encode_visual_pages(v3, images)
    code_to_label = {
        int(code): int(label)
        for code, label in current_source_mapping["code_to_label"].items()
    }
    reconstruction = _plot_reconstruction(
        encoded=encoded,
        labels=labels,
        styles=styles,
        symbols=symbols,
        code_to_label=code_to_label,
        output_path=vis_dir / f"{domain}_reconstruction_{tag}.png",
        state_label=state_label,
        domain=domain,
    )
    addition = None if addition_model is None else _plot_addition(
        v3=v3,
        addition_model=addition_model,
        encoded=encoded,
        labels=labels,
        styles=styles,
        symbols=symbols,
        number_min=int(config.get("number_min", 0)),
        number_max=int(config.get("number_max", len(symbols) - 1)),
        code_to_label=code_to_label,
        output_path=vis_dir / f"{domain}_addition_{tag}.png",
        state_label=state_label,
        num_examples=int(config.get("adaptation_visual_num_addition_examples", 8)),
        sample_seed=int(config.get("adaptation_visual_sample_seed", 20260924)),
    )
    current_match = _plot_code_match(
        confusion=recognition["confusion"],
        symbols=symbols,
        output_path=vis_dir / f"{domain}_code_match_{tag}_current.png",
        state_label=state_label,
        mapping_label="current source mapping",
        domain=domain,
    )
    fixed_match = _plot_code_match(
        confusion=recognition["fixed_confusion"],
        symbols=symbols,
        output_path=vis_dir / f"{domain}_code_match_{tag}_fixed.png",
        state_label=state_label,
        mapping_label="fixed initial source mapping",
        domain=domain,
    )
    result = {
        "tag": tag,
        "state_label": state_label,
        "data_dir": str(data_dir),
        "styles": styles,
        "page_paths": page_paths,
        "reconstruction": reconstruction,
        "addition": addition,
        "current_code_match": current_match,
        "fixed_code_match": fixed_match,
    }
    if bool(config.get("adaptation_visual_foreground_metrics", False)):
        result["foreground_color"] = foreground_visual_metrics(v3, encoded, styles)
    with (vis_dir / f"{domain}_visuals_{tag}.json").open("w", encoding="utf-8") as handle:
        json.dump(result, handle, indent=2)
    if "foreground_color" in result and domain == "ood":
        _plot_foreground_history(vis_dir)
    return result
