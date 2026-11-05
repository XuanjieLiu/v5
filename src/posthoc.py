from __future__ import annotations

import csv
import json
import random
import shutil
import string
from dataclasses import dataclass
from pathlib import Path
from typing import Iterable, Sequence

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import torch
from matplotlib.colors import LinearSegmentedColormap, ListedColormap
from PIL import Image, ImageDraw, ImageFont
from torch.utils.data import DataLoader, Subset

from .adapt import build_teacher_addition_model, estimate_adaptation_source_mapping
from .data import UppercasePageIndex, V3PageDataset, enumerate_int_triplets
from .eval import (
    code_majority_labels_from_counts,
    label_majority_codes_from_counts,
)
from .train import resolve_path, resolve_v3_checkpoint
from .v3_diagnostics import hungarian_code_assignment
from .v3_wrapper import FrozenV3, load_yaml


OOD_STYLE_ORDER = (
    "pink",
    "salmon",
    "gold",
    "lime",
    "cyan",
    "magenta",
    "gray",
    "peru",
)
LETTERS = tuple(string.ascii_uppercase)
ADDITION_LETTERS = LETTERS[:21]

ABSOLUTE_CMAP = LinearSegmentedColormap.from_list(
    "muted_accuracy", ("#f4f2ef", "#b8d0cb", "#527d78")
)
DELTA_CMAP = LinearSegmentedColormap.from_list(
    "muted_delta", ("#b76b6b", "#f6f3ef", "#639477")
)
PAIR_CMAP = ListedColormap(("#c98383", "#7fa98c"))


@dataclass
class StateEvaluation:
    name: str
    step: int
    checkpoint_path: str
    source_mapping: dict
    hungarian: dict | None
    recognition_correct: np.ndarray
    recognition_total: np.ndarray
    recognition_accuracy: np.ndarray
    lmca_rows: list[dict]
    lmca_accuracy: float
    reconstruction_rows: list[dict]
    originals: torch.Tensor
    reconstructions: torch.Tensor

    def json_payload(self) -> dict:
        return {
            "state": self.name,
            "step": self.step,
            "checkpoint_path": self.checkpoint_path,
            "source_mapping": self.source_mapping,
            "source_hungarian_assignment": self.hungarian,
            "reconstruction_mapping_method": "current_majority" if self.hungarian is None else "hungarian",
            "ood_recognition": {
                "styles": list(OOD_STYLE_ORDER),
                "labels": list(LETTERS),
                "correct": self.recognition_correct.tolist(),
                "total": self.recognition_total.tolist(),
                "accuracy_with_overall": self.recognition_accuracy.tolist(),
                "overall_accuracy": float(self.recognition_accuracy[-1, -1]),
            },
            "lmca": {
                "ordered_pair_count": len(self.lmca_rows),
                "accuracy": self.lmca_accuracy,
                "pairs": self.lmca_rows,
            },
            "reconstruction_samples": self.reconstruction_rows,
        }


def source_count_matrix(mapping: dict, n_codes: int = 26) -> np.ndarray:
    counts = np.zeros((n_codes, len(LETTERS)), dtype=np.int64)
    for code, label_counts in mapping.get("counts", {}).items():
        code_idx = int(code)
        if not 0 <= code_idx < n_codes:
            raise ValueError(f"Source mapping contains out-of-range code {code_idx}.")
        for label, count in label_counts.items():
            label_idx = int(label)
            if 0 <= label_idx < len(LETTERS):
                counts[code_idx, label_idx] += int(count)
    return counts


def recognition_grid(correct: np.ndarray, total: np.ndarray) -> np.ndarray:
    """Return the 26x8 cells plus count-weighted Overall row and column."""
    correct = np.asarray(correct, dtype=np.int64)
    total = np.asarray(total, dtype=np.int64)
    expected_shape = (len(LETTERS), len(OOD_STYLE_ORDER))
    if correct.shape != expected_shape or total.shape != expected_shape:
        raise ValueError(
            f"Recognition counts must have shape {expected_shape}, got "
            f"{correct.shape} and {total.shape}."
        )
    grid_correct = np.zeros((27, 9), dtype=np.int64)
    grid_total = np.zeros((27, 9), dtype=np.int64)
    grid_correct[:26, :8] = correct
    grid_total[:26, :8] = total
    grid_correct[:26, 8] = correct.sum(axis=1)
    grid_total[:26, 8] = total.sum(axis=1)
    grid_correct[26, :8] = correct.sum(axis=0)
    grid_total[26, :8] = total.sum(axis=0)
    grid_correct[26, 8] = correct.sum()
    grid_total[26, 8] = total.sum()
    return np.divide(
        grid_correct,
        grid_total,
        out=np.full((27, 9), np.nan, dtype=np.float64),
        where=grid_total > 0,
    )


def validate_balanced_ood_counts(
    total: np.ndarray, expected_per_cell: int | None = None
) -> int:
    total = np.asarray(total, dtype=np.int64)
    if total.shape != (26, 8):
        raise ValueError(f"OOD count matrix must be 26x8, got {total.shape}.")
    unique = np.unique(total)
    if unique.size != 1 or int(unique[0]) <= 0:
        raise ValueError(
            "OOD post-hoc recognition requires the same number of images for "
            f"every style x label cell; got counts {unique.tolist()}."
        )
    count = int(unique[0])
    if expected_per_cell is not None and count != int(expected_per_cell):
        raise ValueError(
            f"Expected {expected_per_cell} samples per OOD cell, got {count}."
        )
    return count


def lmca_layout_mask() -> np.ndarray:
    mask = np.zeros((21, 21), dtype=bool)
    for a, b, _ in enumerate_int_triplets(0, 20):
        mask[a, 20 - b] = True
    return mask


def build_reconstruction_manifest(
    page_index: UppercasePageIndex,
    *,
    seed: int = 20260827,
    styles: Sequence[str] = OOD_STYLE_ORDER,
) -> list[dict]:
    records_by_style = {
        style: sorted(
            (record for record in page_index.records if record.style == style),
            key=lambda record: str(record.path),
        )
        for style in styles
    }
    missing = [style for style, records in records_by_style.items() if not records]
    if missing:
        raise ValueError(f"OOD reconstruction styles are missing: {missing}")
    manifest = []
    for label, letter in enumerate(LETTERS):
        for style_idx, style in enumerate(styles):
            rng = random.Random(seed + label * 1009 + style_idx * 104729)
            record = records_by_style[style][rng.randrange(len(records_by_style[style]))]
            fragment_position = record.letters.index(letter)
            manifest.append(
                {
                    "label": label,
                    "letter": letter,
                    "style": style,
                    "page_path": str(record.path.resolve()),
                    "fragment_position": fragment_position,
                    "crop_x0": fragment_position * page_index.fragment_len,
                }
            )
    if len(manifest) != 26 * len(styles):
        raise AssertionError("Reconstruction manifest must contain 208 fragments.")
    return manifest


def _selected_ood_dataset(
    letter_dir: Path,
    *,
    fragment_len: int,
    max_pages_per_style: int,
) -> tuple[V3PageDataset, list[int]]:
    dataset = V3PageDataset(
        letter_dir,
        fragment_len=fragment_len,
        n_fragments=26,
        deterministic=True,
        sample_seed=0,
    )
    by_style = {style: [] for style in OOD_STYLE_ORDER}
    for idx, record in enumerate(dataset.page_index.records):
        if record.style in by_style:
            by_style[record.style].append(idx)
    missing = [style for style, indices in by_style.items() if not indices]
    if missing:
        raise ValueError(f"OOD test set is missing styles: {missing}")
    selected = []
    for style in OOD_STYLE_ORDER:
        indices = by_style[style]
        if max_pages_per_style > 0:
            indices = indices[:max_pages_per_style]
        selected.extend(indices)
    return dataset, selected


@torch.no_grad()
def evaluate_ood_recognition(
    v3: FrozenV3,
    letter_dir: Path,
    code_to_label: dict[int, int],
    *,
    fragment_len: int,
    batch_size: int,
    num_workers: int,
    max_pages_per_style: int = 0,
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    dataset, selected = _selected_ood_dataset(
        letter_dir,
        fragment_len=fragment_len,
        max_pages_per_style=max_pages_per_style,
    )
    loader = DataLoader(
        Subset(dataset, selected),
        batch_size=batch_size,
        shuffle=False,
        num_workers=num_workers,
        pin_memory=v3.device.type == "cuda",
    )
    style_to_column = {style: idx for idx, style in enumerate(OOD_STYLE_ORDER)}
    correct = np.zeros((26, 8), dtype=np.int64)
    total = np.zeros((26, 8), dtype=np.int64)
    v3.eval()
    for batch in loader:
        images = batch["images"].to(v3.device, non_blocking=True)
        labels = batch["content_labels"].cpu().numpy()
        _, _, _, indices, _ = v3.encode_and_quantize(
            images, freeze_codebook=True
        )
        indices = indices.reshape(images.size(0), -1).cpu().numpy()
        for page_idx, style in enumerate(batch["style_name"]):
            style_idx = style_to_column[str(style)]
            for label, code in zip(labels[page_idx], indices[page_idx]):
                label = int(label)
                total[label, style_idx] += 1
                correct[label, style_idx] += int(
                    code_to_label.get(int(code), -1) == label
                )
    expected = max_pages_per_style if max_pages_per_style > 0 else None
    validate_balanced_ood_counts(total, expected_per_cell=expected)
    return correct, total, recognition_grid(correct, total)


@torch.no_grad()
def evaluate_lmca_pairs(
    *,
    v3: FrozenV3,
    addition_model,
    label_to_code: dict[int, int],
    code_to_label: dict[int, int],
) -> tuple[list[dict], float]:
    triplets = enumerate_int_triplets(0, 20)
    rows = []
    codebook = v3.model.vq.codebook.detach().to(v3.device)
    addition_model.eval()
    for a, b, c in triplets:
        input_codes = [label_to_code.get(value) for value in (a, b, c)]
        pred_code = None
        if all(code is not None for code in input_codes):
            code_indices = torch.tensor(
                input_codes, dtype=torch.long, device=v3.device
            )
            content = codebook[code_indices]
            if not bool(getattr(addition_model, "uses_native_vq", False)):
                expected_dim = int(
                    getattr(addition_model.projector, "content_dim", content.size(-1))
                )
                if content.size(-1) != expected_dim:
                    content = v3.lift_native_vq(content)
            _, _, pred_indices, _ = addition_model.plus_content(
                v3, content[0:1], content[1:2], freeze_codebook=True
            )
            pred_code = int(pred_indices.reshape(-1)[0].item())
        target_code = input_codes[2]
        correct = pred_code is not None and pred_code == target_code
        pred_label = None if pred_code is None else code_to_label.get(pred_code)
        rows.append(
            {
                "a": a,
                "b": b,
                "c": c,
                "target_letter": LETTERS[c],
                "input_code_a": input_codes[0],
                "input_code_b": input_codes[1],
                "target_code": target_code,
                "predicted_code": pred_code,
                "predicted_label": pred_label,
                "predicted_letter": (
                    None if pred_label is None else LETTERS[pred_label]
                ),
                "correct": bool(correct),
                "missing_mapping": any(code is None for code in input_codes),
            }
        )
    if len(rows) != 231:
        raise AssertionError(f"Expected 231 ordered LMCA pairs, got {len(rows)}.")
    accuracy = sum(row["correct"] for row in rows) / len(rows)
    return rows, float(accuracy)


def _load_manifest_images(
    manifest: Sequence[dict], *, fragment_len: int
) -> torch.Tensor:
    images = []
    for row in manifest:
        x0 = int(row["crop_x0"])
        with Image.open(row["page_path"]) as page:
            fragment = page.crop((x0, 0, x0 + fragment_len, page.height)).convert("RGB")
        array = np.asarray(fragment, dtype=np.float32) / 255.0
        images.append(torch.from_numpy(array).permute(2, 0, 1) * 2.0 - 1.0)
    return torch.stack(images)


@torch.no_grad()
def reconstruct_manifest(
    v3: FrozenV3,
    manifest: Sequence[dict],
    hungarian_code_to_label: dict[int, int],
    *,
    fragment_len: int,
    batch_size: int,
    mapping_method: str = "hungarian",
) -> tuple[torch.Tensor, torch.Tensor, list[dict]]:
    originals = _load_manifest_images(manifest, fragment_len=fragment_len)
    reconstructed = []
    code_indices = []
    v3.eval()
    for start in range(0, originals.size(0), batch_size):
        images = originals[start : start + batch_size].unsqueeze(1).to(v3.device)
        _, style, content_vq, indices, _ = v3.encode_and_quantize(
            images, freeze_codebook=True
        )
        recon = v3.reconstruct(content_vq, style)
        reconstructed.append(recon.reshape(-1, *recon.shape[-3:]).cpu())
        code_indices.extend(indices.reshape(-1).cpu().tolist())
    recon_tensor = torch.cat(reconstructed)
    rows = []
    for manifest_row, code in zip(manifest, code_indices):
        predicted_label = hungarian_code_to_label.get(int(code))
        rows.append(
            {
                **manifest_row,
                "code_index": int(code),
                "mapping_method": mapping_method,
                "mapped_label": predicted_label,
                "mapped_letter": (
                    None if predicted_label is None else LETTERS[predicted_label]
                ),
                "hungarian_label": predicted_label if mapping_method == "hungarian" else None,
                "hungarian_letter": LETTERS[predicted_label] if mapping_method == "hungarian" and predicted_label is not None else None,
            }
        )
    return originals, recon_tensor, rows


def _tensor_to_pil(tensor: torch.Tensor) -> Image.Image:
    array = (
        tensor.detach()
        .cpu()
        .clamp(-1, 1)
        .add(1)
        .mul(127.5)
        .round()
        .byte()
        .permute(1, 2, 0)
        .numpy()
    )
    return Image.fromarray(array, mode="RGB")


def _font(size: int) -> ImageFont.ImageFont:
    for path in (
        "/usr/share/fonts/truetype/dejavu/DejaVuSans.ttf",
        "/usr/share/fonts/truetype/liberation2/LiberationSans-Regular.ttf",
    ):
        if Path(path).is_file():
            return ImageFont.truetype(path, size=size)
    return ImageFont.load_default()


def plot_reconstruction_grid(
    originals: torch.Tensor,
    reconstructions: torch.Tensor,
    rows: Sequence[dict],
    output_path: Path,
    *,
    styles: Sequence[str] = OOD_STYLE_ORDER,
) -> None:
    cell_w, image_h, header_h = 72, 108, 30
    row_h = image_h + header_h + 3
    label_w, top_h = 48, 48
    canvas = Image.new(
        "RGB",
        (label_w + 2 * len(styles) * cell_w, top_h + 26 * row_h),
        "#f4f2ef",
    )
    draw = ImageDraw.Draw(canvas)
    label_font = _font(20)
    header_font = _font(15)
    cell_font = _font(14)
    for style_idx, style in enumerate(styles):
        x = label_w + style_idx * 2 * cell_w
        draw.text((x + 4, 2), style, fill="#253238", font=header_font)
        draw.text((x + 5, 25), "original", fill="#54656b", font=cell_font)
        draw.text((x + cell_w + 10, 25), "recon", fill="#54656b", font=cell_font)
    for idx, row in enumerate(rows):
        label = int(row["label"])
        style_idx = styles.index(row["style"])
        y = top_h + label * row_h
        x = label_w + style_idx * 2 * cell_w
        if style_idx == 0:
            draw.text((13, y + header_h + 39), LETTERS[label], fill="#253238", font=label_font)
        original = _tensor_to_pil(originals[idx]).resize((cell_w, image_h))
        recon = _tensor_to_pil(reconstructions[idx]).resize((cell_w, image_h))
        canvas.paste(original, (x, y + header_h))
        canvas.paste(recon, (x + cell_w, y + header_h))
        predicted = row.get("mapped_letter") or row.get("hungarian_letter") or "?"
        draw.text((x + cell_w + 10, y + 5), f"enc:{predicted}", fill="#2f4c55", font=cell_font)
        draw.rectangle(
            (x + cell_w, y + header_h, x + 2 * cell_w - 1, y + header_h + image_h - 1),
            outline="#8a999d",
        )
    output_path.parent.mkdir(parents=True, exist_ok=True)
    canvas.save(output_path)


def plot_recognition_matrix(
    matrix: np.ndarray,
    output_path: Path,
    *,
    title: str,
    difference: bool = False,
    difference_limit: float | None = None,
) -> None:
    matrix = np.asarray(matrix, dtype=np.float64)
    if matrix.shape != (27, 9):
        raise ValueError(f"Recognition plot requires 27x9 values, got {matrix.shape}.")
    if difference:
        limit = max(float(difference_limit or np.nanmax(np.abs(matrix))), 1e-6)
        cmap, vmin, vmax = DELTA_CMAP, -limit, limit
    else:
        cmap, vmin, vmax = ABSOLUTE_CMAP, 0.0, 1.0
    fig, axis = plt.subplots(figsize=(14, 28))
    image = axis.imshow(matrix, cmap=cmap, vmin=vmin, vmax=vmax, aspect="auto")
    axis.set_xticks(range(9), [*OOD_STYLE_ORDER, "Overall"], rotation=35, ha="right")
    axis.set_yticks(range(27), [*LETTERS, "Overall"])
    axis.axhline(25.5, color="#4e5c60", linewidth=1.5)
    axis.axvline(7.5, color="#4e5c60", linewidth=1.5)
    for row in range(27):
        for col in range(9):
            value = matrix[row, col]
            if np.isfinite(value):
                text = f"{value:+.2f}" if difference else f"{value:.2f}"
                axis.text(col, row, text, ha="center", va="center", fontsize=15, color="#172326")
    axis.tick_params(axis="both", labelsize=14)
    axis.set_title(title, pad=16, fontsize=18)
    axis.set_xlabel("OOD style", fontsize=16)
    axis.set_ylabel("true letter", fontsize=16)
    fig.colorbar(image, ax=axis, fraction=0.025, pad=0.02)
    fig.tight_layout()
    fig.savefig(output_path, dpi=180)
    plt.close(fig)


def plot_lmca_pairs(rows: Sequence[dict], output_path: Path, *, title: str) -> None:
    if len(rows) != 231:
        raise ValueError(f"LMCA plot requires 231 ordered pairs, got {len(rows)}.")
    values = np.full((21, 21), np.nan, dtype=np.float64)
    texts = np.full((21, 21), "", dtype=object)
    for row in rows:
        y = int(row["a"])
        x = 20 - int(row["b"])
        values[y, x] = 1.0 if row["correct"] else 0.0
        target = str(row["target_letter"])
        if row["correct"]:
            text = target
        elif row["missing_mapping"] or row["predicted_letter"] is None:
            text = f"{target}->?"
        elif row["predicted_letter"] == target:
            text = f"{target}->{target}*"
        else:
            text = f"{target}->{row['predicted_letter']}"
        texts[y, x] = text
    masked = np.ma.masked_invalid(values)
    fig, axis = plt.subplots(figsize=(20, 20))
    axis.set_facecolor("#ece9e4")
    axis.imshow(masked, cmap=PAIR_CMAP, vmin=0, vmax=1, aspect="equal")
    axis.set_xticks(range(21), list(reversed(ADDITION_LETTERS)))
    axis.set_yticks(range(21), ADDITION_LETTERS)
    axis.tick_params(axis="both", labelsize=14)
    axis.set_xlabel("addend b (reversed)", fontsize=16)
    axis.set_ylabel("addend a", fontsize=16)
    axis.set_xticks(np.arange(-0.5, 21, 1), minor=True)
    axis.set_yticks(np.arange(-0.5, 21, 1), minor=True)
    axis.grid(which="minor", color="#ffffff", linewidth=0.7)
    axis.tick_params(which="minor", bottom=False, left=False)
    for y in range(21):
        for x in range(21):
            if texts[y, x]:
                axis.text(x, y, texts[y, x], ha="center", va="center", fontsize=13.5, color="#1d292c")
    axis.set_title(title, pad=16, fontsize=18)
    fig.tight_layout()
    fig.savefig(output_path, dpi=180)
    plt.close(fig)


def _write_json(payload: dict, path: Path) -> None:
    path.write_text(json.dumps(payload, indent=2), encoding="utf-8")


def _load_checkpoint_state(
    checkpoint_path: Path,
    *,
    v3: FrozenV3,
    addition_model,
) -> int:
    checkpoint = torch.load(checkpoint_path, map_location=v3.device)
    if "v3_model" not in checkpoint:
        raise ValueError(f"Adaptation checkpoint lacks v3_model: {checkpoint_path}")
    v3.model.load_state_dict(checkpoint["v3_model"])
    if "addition_model" in checkpoint:
        addition_model.load_state_dict(checkpoint["addition_model"])
    v3.eval()
    addition_model.eval()
    return int(checkpoint.get("step", 0))


def evaluate_state(
    *,
    name: str,
    step: int,
    checkpoint_path: str,
    v3: FrozenV3,
    addition_model,
    config: dict,
    reconstruction_manifest: Sequence[dict],
    max_pages_per_style: int,
    num_workers: int,
) -> StateEvaluation:
    source_mapping = estimate_adaptation_source_mapping(v3, config)
    counts = source_count_matrix(source_mapping, n_codes=v3.model.vq.codebook.size(0))
    overcomplete = counts.shape[0] > counts.shape[1]
    hungarian = None if overcomplete else hungarian_code_assignment(counts, require_bijection=False)
    code_to_label = code_majority_labels_from_counts(source_mapping["counts"])
    label_to_code = label_majority_codes_from_counts(source_mapping["counts"])
    recognition_correct, recognition_total, recognition_accuracy = evaluate_ood_recognition(
        v3,
        resolve_path(config["ood_test_dir"]),
        code_to_label,
        fragment_len=int(config["fragment_len"]),
        batch_size=int(config.get("eval_page_batch_size", 8)),
        num_workers=num_workers,
        max_pages_per_style=max_pages_per_style,
    )
    lmca_rows, lmca_accuracy = evaluate_lmca_pairs(
        v3=v3,
        addition_model=addition_model,
        label_to_code=label_to_code,
        code_to_label=code_to_label,
    )
    hungarian_code_to_label = code_to_label if overcomplete else {
        int(code): int(label)
        for code, label in hungarian["code_to_label"].items()
    }
    originals, reconstructions, reconstruction_rows = reconstruct_manifest(
        v3,
        reconstruction_manifest,
        hungarian_code_to_label,
        fragment_len=int(config["fragment_len"]),
        batch_size=int(config.get("eval_batch_size", 8)),
        mapping_method="current_majority" if overcomplete else "hungarian",
    )
    return StateEvaluation(
        name=name,
        step=step,
        checkpoint_path=checkpoint_path,
        source_mapping=source_mapping,
        hungarian=hungarian,
        recognition_correct=recognition_correct,
        recognition_total=recognition_total,
        recognition_accuracy=recognition_accuracy,
        lmca_rows=lmca_rows,
        lmca_accuracy=lmca_accuracy,
        reconstruction_rows=reconstruction_rows,
        originals=originals,
        reconstructions=reconstructions,
    )


def _render_state(state: StateEvaluation, run_output: Path) -> None:
    plot_recognition_matrix(
        state.recognition_accuracy,
        run_output / f"ood_recognition_{state.name}.png",
        title=f"OOD recognition ({state.name}, current source majority map)",
    )
    plot_lmca_pairs(
        state.lmca_rows,
        run_output / f"lmca_pairs_{state.name}.png",
        title=f"LMCA ordered pairs ({state.name})",
    )
    plot_reconstruction_grid(
        state.originals,
        state.reconstructions,
        state.reconstruction_rows,
        run_output / f"reconstruction_{state.name}.png",
    )
    _write_json(state.json_payload(), run_output / f"state_{state.name}.json")


def _write_run_csvs(states: Sequence[StateEvaluation], run_output: Path) -> None:
    with (run_output / "recognition_cells.csv").open("w", newline="", encoding="utf-8") as handle:
        writer = csv.DictWriter(
            handle,
            fieldnames=("state", "letter", "style", "correct", "total", "accuracy"),
        )
        writer.writeheader()
        for state in states:
            for label, letter in enumerate(LETTERS):
                for style_idx, style in enumerate(OOD_STYLE_ORDER):
                    writer.writerow(
                        {
                            "state": state.name,
                            "letter": letter,
                            "style": style,
                            "correct": int(state.recognition_correct[label, style_idx]),
                            "total": int(state.recognition_total[label, style_idx]),
                            "accuracy": float(state.recognition_accuracy[label, style_idx]),
                        }
                    )
    with (run_output / "lmca_pairs.csv").open("w", newline="", encoding="utf-8") as handle:
        fieldnames = ("state", *states[0].lmca_rows[0].keys())
        writer = csv.DictWriter(handle, fieldnames=fieldnames)
        writer.writeheader()
        for state in states:
            for row in state.lmca_rows:
                writer.writerow({"state": state.name, **row})


def _write_summary(rows: Sequence[dict], output_root: Path) -> None:
    fieldnames = list(rows[0].keys())
    with (output_root / "summary.csv").open("w", newline="", encoding="utf-8") as handle:
        writer = csv.DictWriter(handle, fieldnames=fieldnames)
        writer.writeheader()
        writer.writerows(rows)
    lines = [
        "# AGUSA Post-hoc Checkpoint Evaluation",
        "",
        "Checkpoint selection follows each run's label-free objective. All recognition "
        "mappings are re-estimated from balanced source pages independently at initial, "
        "best, and final states.",
        "",
        "| Run | Best step | OOD recognition initial/best/final | LMCA initial/best/final |",
        "|---|---:|---:|---:|",
    ]
    for row in rows:
        lines.append(
            f"| [{row['run_name']}]({row['run_name']}/) | {row['best_step']} | "
            f"{row['initial_ood_recognition']:.4f} / {row['best_ood_recognition']:.4f} / "
            f"{row['final_ood_recognition']:.4f} | {row['initial_lmca']:.4f} / "
            f"{row['best_lmca']:.4f} / {row['final_lmca']:.4f} |"
        )
    (output_root / "index.md").write_text("\n".join(lines) + "\n", encoding="utf-8")


def run_posthoc_evaluation(
    run_dirs: Sequence[Path],
    *,
    output_root: Path,
    device: torch.device,
    sample_seed: int = 20260827,
    max_pages_per_style: int = 0,
    num_workers: int = 4,
) -> list[dict]:
    if not run_dirs:
        raise ValueError("At least one AGUSA run directory is required.")
    output_root.mkdir(parents=True, exist_ok=True)
    configs = [load_yaml(run_dir / "config.yaml") for run_dir in run_dirs]
    reference = configs[0]
    compatibility_keys = (
        "resolved_v3_checkpoint_sha256",
        "source_plus_checkpoint",
        "source_mapping_dir",
        "ood_test_dir",
        "fragment_len",
    )
    for run_dir, config in zip(run_dirs[1:], configs[1:]):
        differences = [
            key for key in compatibility_keys if config.get(key) != reference.get(key)
        ]
        if differences:
            raise ValueError(
                f"Post-hoc runs must share source data/models; {run_dir.name} differs in "
                f"{differences}."
            )

    v3_config_path, v3_checkpoint_path = resolve_v3_checkpoint(
        reference["v3_config"], reference["v3_checkpoint"]
    )
    v3 = FrozenV3(
        v3_root=resolve_path(reference["v3_root"]),
        v3_config_path=v3_config_path,
        v3_checkpoint_path=v3_checkpoint_path,
        device=device,
        trainable=False,
        freeze_codebook=True,
    )
    addition_model, _, teacher_metadata = build_teacher_addition_model(
        v3, reference["source_plus_checkpoint"]
    )
    initial_v3_state = {
        key: value.detach().cpu().clone() for key, value in v3.model.state_dict().items()
    }
    initial_plus_state = {
        key: value.detach().cpu().clone()
        for key, value in addition_model.state_dict().items()
    }
    ood_index = UppercasePageIndex(
        resolve_path(reference["ood_test_dir"]),
        fragment_len=int(reference["fragment_len"]),
    )
    reconstruction_manifest = build_reconstruction_manifest(
        ood_index, seed=sample_seed
    )
    _write_json(
        {
            "seed": sample_seed,
            "sample_count": len(reconstruction_manifest),
            "samples": reconstruction_manifest,
        },
        output_root / "reconstruction_manifest.json",
    )

    initial = evaluate_state(
        name="initial",
        step=0,
        checkpoint_path=str(v3_checkpoint_path),
        v3=v3,
        addition_model=addition_model,
        config=reference,
        reconstruction_manifest=reconstruction_manifest,
        max_pages_per_style=max_pages_per_style,
        num_workers=num_workers,
    )
    all_states: dict[str, list[StateEvaluation]] = {}
    for run_dir, config in zip(run_dirs, configs):
        run_output = output_root / run_dir.name
        run_output.mkdir(parents=True, exist_ok=True)
        v3.model.load_state_dict(initial_v3_state)
        addition_model.load_state_dict(initial_plus_state)
        run_initial = StateEvaluation(
            **{
                **initial.__dict__,
                "originals": initial.originals.clone(),
                "reconstructions": initial.reconstructions.clone(),
                "reconstruction_rows": [dict(row) for row in initial.reconstruction_rows],
            }
        )
        _render_state(run_initial, run_output)
        states = [run_initial]
        for state_name, filename in (("best", "best_1.pt"), ("final", "latest.pt")):
            checkpoint_path = run_dir / filename
            if not checkpoint_path.is_file():
                raise FileNotFoundError(checkpoint_path)
            step = _load_checkpoint_state(
                checkpoint_path, v3=v3, addition_model=addition_model
            )
            state = evaluate_state(
                name=state_name,
                step=step,
                checkpoint_path=str(checkpoint_path.resolve()),
                v3=v3,
                addition_model=addition_model,
                config=config,
                reconstruction_manifest=reconstruction_manifest,
                max_pages_per_style=max_pages_per_style,
                num_workers=num_workers,
            )
            _render_state(state, run_output)
            states.append(state)
        _write_run_csvs(states, run_output)
        all_states[run_dir.name] = states

    differences = []
    for states in all_states.values():
        differences.extend(
            (
                states[1].recognition_accuracy - states[0].recognition_accuracy,
                states[2].recognition_accuracy - states[1].recognition_accuracy,
            )
        )
    difference_limit = max(
        0.05,
        max(float(np.nanmax(np.abs(values))) for values in differences),
    )
    summary_rows = []
    for run_name, states in all_states.items():
        initial_state, best_state, final_state = states
        run_output = output_root / run_name
        plot_recognition_matrix(
            best_state.recognition_accuracy - initial_state.recognition_accuracy,
            run_output / "ood_recognition_delta_best_minus_initial.png",
            title="OOD recognition delta: best - initial",
            difference=True,
            difference_limit=difference_limit,
        )
        plot_recognition_matrix(
            final_state.recognition_accuracy - best_state.recognition_accuracy,
            run_output / "ood_recognition_delta_final_minus_best.png",
            title="OOD recognition delta: final - best",
            difference=True,
            difference_limit=difference_limit,
        )
        summary_rows.append(
            {
                "run_name": run_name,
                "best_step": best_state.step,
                "final_step": final_state.step,
                "initial_ood_recognition": float(initial_state.recognition_accuracy[-1, -1]),
                "best_ood_recognition": float(best_state.recognition_accuracy[-1, -1]),
                "final_ood_recognition": float(final_state.recognition_accuracy[-1, -1]),
                "best_minus_initial_ood": float(
                    best_state.recognition_accuracy[-1, -1]
                    - initial_state.recognition_accuracy[-1, -1]
                ),
                "final_minus_best_ood": float(
                    final_state.recognition_accuracy[-1, -1]
                    - best_state.recognition_accuracy[-1, -1]
                ),
                "initial_lmca": initial_state.lmca_accuracy,
                "best_lmca": best_state.lmca_accuracy,
                "final_lmca": final_state.lmca_accuracy,
                "best_minus_initial_lmca": best_state.lmca_accuracy - initial_state.lmca_accuracy,
                "final_minus_best_lmca": final_state.lmca_accuracy - best_state.lmca_accuracy,
            }
        )
    _write_summary(summary_rows, output_root)
    _write_json(
        {
            "run_count": len(run_dirs),
            "runs": [run_dir.name for run_dir in run_dirs],
            "device": str(device),
            "sample_seed": sample_seed,
            "max_pages_per_style": max_pages_per_style,
            "difference_color_limit": difference_limit,
            "teacher": teacher_metadata,
        },
        output_root / "evaluation_metadata.json",
    )
    return summary_rows


def copy_initial_outputs(source_dir: Path, target_dirs: Iterable[Path]) -> None:
    """Small utility retained for external report builders."""
    for target_dir in target_dirs:
        target_dir.mkdir(parents=True, exist_ok=True)
        for path in source_dir.glob("*initial*"):
            shutil.copy2(path, target_dir / path.name)
