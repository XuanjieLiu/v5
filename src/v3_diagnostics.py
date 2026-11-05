from __future__ import annotations

import math
from collections import Counter, defaultdict
from pathlib import Path
from typing import Dict

import numpy as np
import torch
from scipy.optimize import linear_sum_assignment

from .data import UppercasePageIndex
from .code_metrics import code_semantics


NestedCounter = Dict[int, Counter]


def _nested_counter_to_dict(counter: NestedCounter) -> dict:
    return {
        str(key): {str(inner_key): int(value) for inner_key, value in counts.items()}
        for key, counts in sorted(counter.items())
    }


def _majority_micro_purity(counter: NestedCounter) -> float:
    total = 0
    correct = 0
    for counts in counter.values():
        count_total = sum(counts.values())
        if count_total <= 0:
            continue
        total += count_total
        correct += counts.most_common(1)[0][1]
    return correct / max(total, 1)


def hungarian_code_assignment(counts: np.ndarray, *, require_bijection=True) -> dict:
    """Return the globally optimal label/code bijection for a count matrix.

    ``counts`` is indexed as ``[code, label]``. AOST requires a square table so
    every source label receives exactly one canonical VQ atom.
    """
    counts = np.asarray(counts, dtype=np.int64)
    if counts.ndim != 2 or (require_bijection and counts.shape[0] != counts.shape[1]):
        raise ValueError(
            "Hungarian canonical assignment requires a square [code, label] "
            f"matrix, got {tuple(counts.shape)}."
        )
    rows, cols = linear_sum_assignment(-counts)
    label_to_code = {int(label): int(code) for code, label in zip(rows, cols)}
    code_to_label = {int(code): int(label) for code, label in zip(rows, cols)}
    matched_count = int(counts[rows, cols].sum())
    total_count = int(counts.sum())
    return {
        "label_to_code": {
            str(label): code for label, code in sorted(label_to_code.items())
        },
        "code_to_label": {
            str(code): label for code, label in sorted(code_to_label.items())
        },
        "matched_count": matched_count,
        "total_count": total_count,
        "accuracy": matched_count / max(total_count, 1),
    }


def _assignment_metrics(counts: np.ndarray) -> dict:
    counts = np.asarray(counts, dtype=np.float64)
    semantics = code_semantics(counts)
    usage = counts.sum(axis=1)
    total = float(usage.sum())
    if total <= 0:
        return {
            "oracle_one_to_one_accuracy": semantics["oracle_one_to_one_accuracy"],
            "macro_atom_purity": 0.0,
            "codebook_purity": 0.0,
            "active_codes": 0,
            "usage_perplexity": 0.0,
            "dominant_label_coverage": 0,
        }
    active = usage > 0
    usage_prob = usage[active] / total
    normalized = counts / (counts.sum(axis=1, keepdims=True) + 1e-7)
    normalized_total = float(normalized.sum())
    dominant_labels = np.argmax(counts[active], axis=1)
    return {
        "oracle_one_to_one_accuracy": semantics["oracle_one_to_one_accuracy"],
        "macro_atom_purity": (
            float(normalized.max(axis=1).sum() / normalized_total)
            if normalized_total > 0
            else 0.0
        ),
        "codebook_purity": float(counts.max(axis=1).sum() / total),
        "active_codes": int(active.sum()),
        "usage_perplexity": float(
            np.exp(-np.sum(usage_prob * np.log(usage_prob)))
        ),
        "dominant_label_coverage": int(len(np.unique(dominant_labels))),
    }


def _summarize_label_mapping(
    *,
    label_to_code_counts: NestedCounter,
    code_to_label_counts: NestedCounter,
    number_min: int,
    number_max: int,
) -> dict:
    labels = list(range(number_min, number_max + 1))
    restricted_label_to_code_counts: NestedCounter = {
        label: label_to_code_counts[label] for label in labels
    }
    restricted_code_to_label_counts: NestedCounter = defaultdict(Counter)
    for code, counts in code_to_label_counts.items():
        restricted_counts = Counter(
            {label: count for label, count in counts.items() if number_min <= label <= number_max}
        )
        if sum(restricted_counts.values()) > 0:
            restricted_code_to_label_counts[code] = restricted_counts

    label_rows = {}
    majority_code_by_label: Dict[int, int] = {}
    for label in labels:
        counts = restricted_label_to_code_counts[label]
        total = sum(counts.values())
        if total == 0:
            label_rows[str(label)] = {
                "letter": chr(ord("A") + label),
                "total": 0,
                "majority_code": None,
                "majority_count": 0,
                "majority_purity": None,
                "top_codes": [],
            }
            continue
        majority_code, majority_count = counts.most_common(1)[0]
        majority_code_by_label[label] = int(majority_code)
        label_rows[str(label)] = {
            "letter": chr(ord("A") + label),
            "total": int(total),
            "majority_code": int(majority_code),
            "majority_count": int(majority_count),
            "majority_purity": majority_count / total,
            "top_codes": [[int(code), int(count)] for code, count in counts.most_common(5)],
        }

    code_rows = {}
    for code, restricted_counts in sorted(restricted_code_to_label_counts.items()):
        total = sum(restricted_counts.values())
        majority_label, majority_count = restricted_counts.most_common(1)[0]
        code_rows[str(code)] = {
            "total": int(total),
            "majority_label": int(majority_label),
            "majority_letter": chr(ord("A") + majority_label),
            "majority_count": int(majority_count),
            "majority_purity": majority_count / total,
            "top_labels": [[int(label), int(count)] for label, count in restricted_counts.most_common(5)],
        }

    code_sharing = Counter(majority_code_by_label.values())
    unique_majority_codes = len(code_sharing)
    unique_label_count = sum(1 for code in majority_code_by_label.values() if code_sharing[code] == 1)
    num_labels = max(len(labels), 1)
    label_coverage = len(majority_code_by_label) / num_labels
    unique_majority_code_fraction = unique_majority_codes / num_labels
    one_to_one_label_fraction = unique_label_count / num_labels
    label_purity = _majority_micro_purity(restricted_label_to_code_counts)
    code_purity = _majority_micro_purity(restricted_code_to_label_counts)
    one_to_one_score = (
        label_purity + code_purity + unique_majority_code_fraction + one_to_one_label_fraction
    ) / 4.0

    return {
        "label_majority_micro_purity": label_purity,
        "code_majority_micro_purity": code_purity,
        "observed_code_count": len(restricted_code_to_label_counts),
        "label_coverage": label_coverage,
        "unique_majority_codes": unique_majority_codes,
        "unique_majority_code_fraction": unique_majority_code_fraction,
        "one_to_one_label_fraction": one_to_one_label_fraction,
        "one_to_one_score": one_to_one_score,
        "majority_code_by_label": {str(k): int(v) for k, v in sorted(majority_code_by_label.items())},
        "label_to_code": label_rows,
        "code_to_label": code_rows,
        "raw_label_to_code_counts": _nested_counter_to_dict(label_to_code_counts),
        "raw_code_to_label_counts": _nested_counter_to_dict(code_to_label_counts),
    }


def _summarize_style_leakage(code_to_style_counts: NestedCounter, style_metadata: dict) -> dict:
    style_count = len(style_metadata.get("style_to_idx", {}))
    style_purity = _majority_micro_purity(code_to_style_counts)
    chance = 1.0 / max(style_count, 1)
    if style_count <= 1:
        leakage_over_chance = 0.0
    else:
        leakage_over_chance = max(0.0, min(1.0, (style_purity - chance) / (1.0 - chance)))

    code_rows = {}
    idx_to_style = {int(k): v for k, v in style_metadata.get("idx_to_style", {}).items()}
    for code, counts in sorted(code_to_style_counts.items()):
        total = sum(counts.values())
        if total == 0:
            continue
        majority_style, majority_count = counts.most_common(1)[0]
        code_rows[str(code)] = {
            "total": int(total),
            "majority_style": idx_to_style.get(int(majority_style), str(majority_style)),
            "majority_style_idx": int(majority_style),
            "majority_count": int(majority_count),
            "majority_purity": majority_count / total,
            "top_styles": [
                [idx_to_style.get(int(style), str(style)), int(count)] for style, count in counts.most_common(5)
            ],
        }
    return {
        "observed_style_count": int(style_count),
        "content_style_majority_micro_purity": style_purity,
        "content_style_chance_purity": chance,
        "content_style_leakage_over_chance": leakage_over_chance,
        "code_to_style": code_rows,
        "raw_code_to_style_counts": _nested_counter_to_dict(code_to_style_counts),
    }


def _codebook_summary(v3_wrapper, initial_codebook: torch.Tensor | None) -> dict:
    codebook = v3_wrapper.model.vq.codebook.detach().float().cpu()
    summary = {
        "codebook_mean_norm": float(codebook.norm(dim=-1).mean().item()),
        "codebook_std_norm": float(codebook.norm(dim=-1).std(unbiased=False).item()),
        "codebook_min_norm": float(codebook.norm(dim=-1).min().item()),
        "codebook_max_norm": float(codebook.norm(dim=-1).max().item()),
    }
    if initial_codebook is not None and tuple(initial_codebook.shape) == tuple(codebook.shape):
        delta = codebook - initial_codebook.float().cpu()
        summary.update(
            {
                "codebook_l2_from_init": float(delta.norm(dim=-1).mean().item()),
                "codebook_rms_from_init": float(math.sqrt(delta.pow(2).mean().item())),
                "codebook_max_l2_from_init": float(delta.norm(dim=-1).max().item()),
            }
        )
    else:
        summary.update(
            {
                "codebook_l2_from_init": None,
                "codebook_rms_from_init": None,
                "codebook_max_l2_from_init": None,
            }
        )
    return summary


@torch.no_grad()
def compute_v3_content_diagnostics(
    *,
    v3_wrapper,
    letter_dir: str | Path,
    batch_size: int,
    fragment_len: int,
    max_pages: int,
    number_min: int,
    number_max: int,
    number_to_letter: Dict[int, str],
    content_symbols: str | None = None,
    initial_codebook: torch.Tensor | None = None,
    reference_assignments: torch.Tensor | None = None,
    step: int | None = None,
) -> dict:
    page_index = UppercasePageIndex(
        letter_dir,
        fragment_len=fragment_len,
        content_symbols=content_symbols,
    )
    fragments, labels, styles, style_metadata = page_index.load_all_fragments_with_metadata(max_pages=max_pages)

    label_to_code_counts: NestedCounter = defaultdict(Counter)
    code_to_label_counts: NestedCounter = defaultdict(Counter)
    code_to_style_counts: NestedCounter = defaultdict(Counter)
    assignment_chunks = []

    was_training = v3_wrapper.model.training
    v3_wrapper.eval()
    for start in range(0, fragments.size(0), batch_size):
        stop = start + batch_size
        batch = fragments[start:stop].unsqueeze(1).to(v3_wrapper.device)
        _, _, _, indices, _ = v3_wrapper.encode_and_quantize(batch, freeze_codebook=True)
        idx_flat = indices.reshape(-1).detach().cpu()
        assignment_chunks.append(idx_flat)
        label_flat = labels[start:stop].reshape(-1)
        style_flat = styles[start:stop].reshape(-1)
        for atom_idx, label_idx, style_idx in zip(idx_flat.tolist(), label_flat.tolist(), style_flat.tolist()):
            code = int(atom_idx)
            label = int(label_idx)
            style = int(style_idx)
            label_to_code_counts[label][code] += 1
            code_to_label_counts[code][label] += 1
            code_to_style_counts[code][style] += 1
    if was_training:
        v3_wrapper.train()

    assignments = torch.cat(assignment_chunks, dim=0)
    if reference_assignments is None:
        assignment_agreement = None
    else:
        reference = reference_assignments.detach().cpu().reshape(-1)
        if reference.numel() != assignments.numel():
            raise ValueError(
                "Reference/current V3 assignments have different fragment counts: "
                f"{reference.numel()} != {assignments.numel()}."
            )
        assignment_agreement = float((assignments == reference).float().mean().item())

    code_to_symbol: Dict[str, str] = {}
    code_to_label: Dict[str, int] = {}
    code_counts: Dict[str, Dict[str, int]] = {}
    for atom_idx, label_counts in sorted(code_to_label_counts.items()):
        best_label = max(label_counts.items(), key=lambda item: item[1])[0]
        code_to_label[str(atom_idx)] = int(best_label)
        code_to_symbol[str(atom_idx)] = page_index.content_symbols[int(best_label)]
        code_counts[str(atom_idx)] = {str(k): int(v) for k, v in sorted(label_counts.items())}
    mapping = {
        "code_to_symbol": code_to_symbol,
        "code_to_letter": code_to_symbol,
        "code_to_label": code_to_label,
        "counts": code_counts,
        "max_pages": int(max_pages),
    }

    label_summary = _summarize_label_mapping(
        label_to_code_counts=label_to_code_counts,
        code_to_label_counts=code_to_label_counts,
        number_min=number_min,
        number_max=number_max,
    )
    n_codes = int(v3_wrapper.model.vq.codebook.size(0))
    n_labels = len(page_index.content_symbols)
    confusion = np.zeros((n_codes, n_labels), dtype=np.int64)
    for code, counts in code_to_label_counts.items():
        for label, count in counts.items():
            if 0 <= int(code) < n_codes and 0 <= int(label) < n_labels:
                confusion[int(code), int(label)] = int(count)
    assignment_summary = _assignment_metrics(confusion)
    overcomplete = n_codes > n_labels
    hungarian_assignment = None if overcomplete else hungarian_code_assignment(confusion, require_bijection=False)
    style_summary = _summarize_style_leakage(code_to_style_counts, style_metadata)
    codebook_summary = _codebook_summary(v3_wrapper, initial_codebook)
    summary = {
        "ran": True,
        "overcomplete": overcomplete,
        "metric_policy": "majority_and_purity" if overcomplete else "majority_purity_and_one_to_one",
        "step": step,
        "max_pages": int(max_pages),
        "fragment_count": int(style_metadata["fragment_count"]),
        "page_count": int(style_metadata["page_count"]),
        "observed_code_count": label_summary["observed_code_count"],
        "label_majority_micro_purity": label_summary["label_majority_micro_purity"],
        "code_majority_micro_purity": label_summary["code_majority_micro_purity"],
        "label_coverage": label_summary["label_coverage"],
        "unique_majority_codes": label_summary["unique_majority_codes"],
        "unique_majority_code_fraction": label_summary["unique_majority_code_fraction"],
        "one_to_one_label_fraction": label_summary["one_to_one_label_fraction"],
        "one_to_one_score": None if overcomplete else label_summary["one_to_one_score"],
        "oracle_one_to_one_accuracy": assignment_summary["oracle_one_to_one_accuracy"],
        "macro_atom_purity": assignment_summary["macro_atom_purity"],
        "codebook_purity": assignment_summary["codebook_purity"],
        "active_codes": assignment_summary["active_codes"],
        "usage_perplexity": assignment_summary["usage_perplexity"],
        "dominant_label_coverage": assignment_summary["dominant_label_coverage"],
        "assignment_agreement": assignment_agreement,
        "observed_style_count": style_summary["observed_style_count"],
        "content_style_majority_micro_purity": style_summary["content_style_majority_micro_purity"],
        "content_style_chance_purity": style_summary["content_style_chance_purity"],
        "content_style_leakage_over_chance": style_summary["content_style_leakage_over_chance"],
        **codebook_summary,
    }
    return {
        "step": step,
        "number_to_letter": {str(k): v for k, v in sorted(number_to_letter.items())},
        "mapping": mapping,
        "mapping_summary": label_summary,
        "style_summary": style_summary,
        "style_metadata": style_metadata,
        "confusion_code_by_label": confusion.tolist(),
        "hungarian_assignment": hungarian_assignment,
        "summary": summary,
        "_assignment_indices": assignments,
    }
