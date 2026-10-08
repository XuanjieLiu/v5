from __future__ import annotations

from collections import defaultdict
from pathlib import Path
from typing import Dict, Iterable, List, Sequence, Tuple

import torch
import torch.nn.functional as F

from .data import UppercasePageIndex
from .plus_model import arithmetic_codebook, full_symmetry_loss


def validate_balanced_label_samples(
    labels: torch.Tensor, *, label_count: int = 26
) -> Dict[str, int]:
    """Require exactly equal diagnostic sample counts for every label."""
    counts = torch.bincount(labels.reshape(-1).long().cpu(), minlength=label_count)
    if counts.numel() != label_count or not bool(
        torch.all(counts == counts[0]).item()
    ):
        raise ValueError(
            f"Code-mapping evaluation requires equal image counts for all {label_count} "
            f"labels; got {counts.tolist()}."
        )
    return {str(label): int(count) for label, count in enumerate(counts.tolist())}


def estimate_codebook_mapping(
    v3_wrapper,
    letter_dir: str | Path,
    batch_size: int,
    fragment_len: int,
    max_pages: int,
    content_symbols: str | None = None,
) -> Dict[str, object]:
    page_index = UppercasePageIndex(
        letter_dir,
        fragment_len=fragment_len,
        content_symbols=content_symbols,
    )
    fragments, labels = page_index.load_all_fragments(max_pages=max_pages)
    label_sample_counts = validate_balanced_label_samples(
        labels, label_count=len(page_index.content_symbols)
    )
    counts: Dict[int, Dict[int, int]] = defaultdict(lambda: defaultdict(int))
    for start in range(0, fragments.size(0), batch_size):
        batch = fragments[start : start + batch_size].unsqueeze(1).to(v3_wrapper.device)
        with torch.no_grad():
            _, _, _, indices, _ = v3_wrapper.encode_and_quantize(batch)
        idx_flat = indices.reshape(-1).detach().cpu()
        label_flat = labels[start : start + batch_size].reshape(-1)
        for atom_idx, label_idx in zip(idx_flat.tolist(), label_flat.tolist()):
            counts[int(atom_idx)][int(label_idx)] += 1

    code_counts: Dict[str, Dict[str, int]] = {}
    for atom_idx, label_counts in counts.items():
        code_counts[str(atom_idx)] = {str(k): int(v) for k, v in label_counts.items()}
    code_to_label_int = code_majority_labels_from_counts(code_counts)
    code_to_label = {
        str(code): label for code, label in sorted(code_to_label_int.items())
    }
    code_to_symbol = {
        str(code): page_index.content_symbols[label]
        for code, label in sorted(code_to_label_int.items())
    }
    label_to_code = label_majority_codes_from_counts(code_counts)
    return {
        "code_to_symbol": code_to_symbol,
        "code_to_letter": code_to_symbol,
        "code_to_label": code_to_label,
        "label_to_code": {str(label): code for label, code in label_to_code.items()},
        "counts": code_counts,
        "label_sample_counts": label_sample_counts,
        "label_samples_balanced": True,
        "max_pages": max_pages,
    }


def label_majority_codes_from_counts(
    code_counts: Dict[int | str, Dict[int | str, int]],
) -> Dict[int, int]:
    """Return each observed label's most frequent VQ code."""
    label_candidates: Dict[int, List[Tuple[int, int]]] = defaultdict(list)
    for code, label_counts in code_counts.items():
        code_idx = int(code)
        for label, count in label_counts.items():
            count = int(count)
            if count > 0:
                label_candidates[int(label)].append((code_idx, count))
    return {
        label: max(candidates, key=lambda item: (item[1], -item[0]))[0]
        for label, candidates in sorted(label_candidates.items())
    }


def code_majority_labels_from_counts(
    code_counts: Dict[int | str, Dict[int | str, int]],
) -> Dict[int, int]:
    """Return each observed code's most frequent label."""
    result: Dict[int, int] = {}
    for code, label_counts in code_counts.items():
        candidates = [
            (int(label), int(count))
            for label, count in label_counts.items()
            if int(count) > 0
        ]
        if candidates:
            result[int(code)] = max(
                candidates, key=lambda item: (item[1], -item[0])
            )[0]
    return dict(sorted(result.items()))


def label_majority_codes_from_mapping(mapping: Dict[str, object]) -> Dict[int, int]:
    """Normalize or derive the current label-to-majority-code mapping."""
    label_to_code = mapping.get("label_to_code")
    if isinstance(label_to_code, dict):
        return {int(label): int(code) for label, code in label_to_code.items()}
    counts = mapping.get("counts", {})
    if not isinstance(counts, dict):
        return {}
    return label_majority_codes_from_counts(counts)


def majority_label_code_consistency_metrics(
    *,
    label_to_code: Dict[int | str, int | str],
    code_to_label: Dict[int | str, int | str],
    label_counts: Sequence[int] = (21, 26),
) -> Dict[str, float | int]:
    """Measure label -> majority code -> majority label round-trip health."""
    normalized_label_to_code = {
        int(label): int(code) for label, code in label_to_code.items()
    }
    normalized_code_to_label = {
        int(code): int(label) for code, label in code_to_label.items()
    }
    result: Dict[str, float | int] = {}
    for label_count in dict.fromkeys(int(value) for value in label_counts):
        healthy_count = 0
        missing_code_count = 0
        mismatch_count = 0
        for label in range(label_count):
            majority_code = normalized_label_to_code.get(label)
            if majority_code is None:
                missing_code_count += 1
                continue
            if normalized_code_to_label.get(majority_code) == label:
                healthy_count += 1
            else:
                mismatch_count += 1
        prefix = f"mlccr_{label_count}"
        result[prefix] = healthy_count / label_count
        result[f"{prefix}_healthy_label_count"] = healthy_count
        result[f"{prefix}_label_count"] = label_count
        result[f"{prefix}_missing_majority_code_count"] = missing_code_count
        result[f"{prefix}_roundtrip_mismatch_count"] = mismatch_count
    return result


def majority_label_code_consistency_from_mapping(
    mapping: Dict[str, object],
    *,
    label_counts: Sequence[int] = (21, 26),
) -> Dict[str, float | int]:
    """Compute MLCCR from a saved/current code-content mapping payload."""
    counts = mapping.get("counts")
    if isinstance(counts, dict) and counts:
        label_to_code = label_majority_codes_from_counts(counts)
        code_to_label = code_majority_labels_from_counts(counts)
    else:
        label_to_code = label_majority_codes_from_mapping(mapping)
        raw_code_to_label = mapping.get("code_to_label", {})
        code_to_label = (
            raw_code_to_label if isinstance(raw_code_to_label, dict) else {}
        )
    return majority_label_code_consistency_metrics(
        label_to_code=label_to_code,
        code_to_label=code_to_label,
        label_counts=label_counts,
    )


def compare_code_majority_mappings(
    reference_mapping: Dict[int | str, int | str],
    current_mapping: Dict[int | str, int | str],
    *,
    label_max: int | None = None,
) -> Dict[str, float | int]:
    """Compare code identities using independently estimated majority labels."""
    reference = {int(code): int(label) for code, label in reference_mapping.items()}
    current = {int(code): int(label) for code, label in current_mapping.items()}
    compared_codes = [
        code
        for code, label in reference.items()
        if label_max is None or label <= int(label_max)
    ]
    matching = sum(
        reference[code] == current.get(code) for code in compared_codes
    )
    return {
        "agreement": matching / max(len(compared_codes), 1),
        "matching_code_count": int(matching),
        "compared_code_count": int(len(compared_codes)),
    }


def _indices_to_numbers(indices: torch.Tensor, code_to_number: Dict[int, int]) -> torch.Tensor:
    flat = indices.reshape(-1).detach().cpu().tolist()
    mapped = [code_to_number.get(int(idx), -1) for idx in flat]
    return torch.tensor(mapped, dtype=torch.long).reshape(indices.shape)


@torch.no_grad()
def evaluate_label_majority_code_arithmetic(
    *,
    addition_model,
    v3_wrapper,
    triplets: Sequence[tuple[int, int, int]] | torch.Tensor,
    label_to_code: Dict[int, int] | Dict[str, int],
) -> Dict[str, float | int]:
    """Evaluate addition using the current majority VQ code for each label.

    LMCA idealizes away image-level encoder errors. A triplet with any unmapped
    label remains in the denominator and is counted as incorrect.
    """
    normalized_mapping = {int(label): int(code) for label, code in label_to_code.items()}
    numbers = torch.as_tensor(triplets, dtype=torch.long, device=v3_wrapper.device)
    if numbers.ndim != 2 or numbers.size(1) != 3:
        raise ValueError("LMCA triplets must have shape [N, 3].")

    total_count = int(numbers.size(0))
    valid_rows = torch.tensor(
        [
            all(int(label) in normalized_mapping for label in row)
            for row in numbers.detach().cpu().tolist()
        ],
        dtype=torch.bool,
        device=v3_wrapper.device,
    )
    mapped_count = int(valid_rows.sum().item())
    correct_count = 0
    if mapped_count > 0:
        valid_numbers = numbers[valid_rows]
        code_indices = torch.tensor(
            [
                [normalized_mapping[int(label)] for label in row]
                for row in valid_numbers.detach().cpu().tolist()
            ],
            dtype=torch.long,
            device=v3_wrapper.device,
        )
        codebook = arithmetic_codebook(v3_wrapper).to(v3_wrapper.device)
        if int(code_indices.min().item()) < 0 or int(code_indices.max().item()) >= int(
            codebook.size(0)
        ):
            raise ValueError("LMCA mapping contains an out-of-range VQ code id.")
        code_content = codebook[code_indices]
        if not bool(getattr(addition_model, "uses_native_vq", False)):
            projector = getattr(addition_model, "projector", None)
            expected_dim = int(
                getattr(projector, "content_dim", code_content.size(-1))
            )
            if code_content.size(-1) != expected_dim:
                code_content = v3_wrapper.lift_native_vq(code_content)

        was_training = addition_model.training
        addition_model.eval()
        _, _, pred_indices, _ = addition_model.plus_content(
            v3_wrapper,
            code_content[:, 0],
            code_content[:, 1],
            freeze_codebook=True,
        )
        if was_training:
            addition_model.train()
        correct_count = int(
            (pred_indices.reshape(-1) == code_indices[:, 2].reshape(-1)).sum().item()
        )

    return {
        "label_majority_code_accuracy": correct_count / max(total_count, 1),
        "label_majority_code_correct_count": correct_count,
        "label_majority_code_count": total_count,
        "label_majority_code_mapped_count": mapped_count,
        "label_majority_code_missing_mapping_count": total_count - mapped_count,
    }


def target_vq_cross_entropy(
    logits: torch.Tensor,
    target_content: torch.Tensor,
    target_indices: torch.Tensor,
    v3_wrapper,
    *,
    mode: str = "hard",
    soft_temperature: float = 1.0,
    soft_top_k: int = 0,
) -> torch.Tensor:
    if mode == "hard":
        if target_indices.ndim > 1:
            target_indices = target_indices[:, 0]
        return F.cross_entropy(logits, target_indices)
    if mode != "soft":
        raise ValueError("target_vq_ce_mode must be 'hard' or 'soft'.")

    codebook = v3_wrapper.model.vq.codebook.detach().to(target_content.device)
    distances = torch.sum((target_content.unsqueeze(1) - codebook.unsqueeze(0)) ** 2, dim=-1)
    target_logits = -distances / max(float(soft_temperature), 1e-8)
    if soft_top_k > 0 and soft_top_k < target_logits.size(-1):
        _, keep = torch.topk(target_logits, k=int(soft_top_k), dim=-1)
        mask = torch.full_like(target_logits, float("-inf"))
        target_logits = mask.scatter(dim=-1, index=keep, src=target_logits.gather(dim=-1, index=keep))
    target_probs = F.softmax(target_logits, dim=-1)
    log_probs = F.log_softmax(logits, dim=-1)
    return -(target_probs * log_probs).sum(dim=-1).mean()


@torch.no_grad()
def evaluate_canonical_arithmetic_table(
    *,
    addition_model,
    v3_wrapper,
    triplets: Sequence[tuple[int, int, int]],
    label_to_code: Dict[int, int] | Dict[str, int],
    temperature: float = 1.0,
) -> Dict[str, object]:
    """Evaluate a code-logits operator on every Hungarian-canonical pair."""
    if addition_model.prediction_mode != "code_logits":
        raise ValueError("Canonical arithmetic-table evaluation requires code_logits.")
    normalized_mapping = {int(label): int(code) for label, code in label_to_code.items()}
    numbers = torch.tensor(list(triplets), dtype=torch.long, device=v3_wrapper.device)
    if numbers.ndim != 2 or numbers.size(1) != 3:
        raise ValueError("Canonical arithmetic triplets must have shape [N, 3].")
    missing = sorted(set(numbers.reshape(-1).tolist()).difference(normalized_mapping))
    if missing:
        raise ValueError(f"Canonical mapping is missing labels: {missing}")
    mapping = torch.full(
        (max(normalized_mapping) + 1,),
        -1,
        dtype=torch.long,
        device=v3_wrapper.device,
    )
    for label, code in normalized_mapping.items():
        mapping[label] = code
    canonical_indices = mapping[numbers]
    codebook = v3_wrapper.model.vq.codebook.detach().to(v3_wrapper.device)
    canonical_content = codebook[canonical_indices]

    was_training = addition_model.training
    addition_model.eval()
    pred_raw, pred_vq, pred_indices, _ = addition_model.plus_content(
        v3_wrapper,
        canonical_content[:, 0],
        canonical_content[:, 1],
        freeze_codebook=True,
    )
    logits = addition_model.codebook_logits(
        v3_wrapper,
        pred_raw,
        temperature=temperature,
    )
    targets = canonical_indices[:, 2]
    probs = F.softmax(logits, dim=-1)
    target_probs = probs.gather(1, targets[:, None]).squeeze(1)
    masked_logits = logits.clone()
    masked_logits.scatter_(1, targets[:, None], float("-inf"))
    target_logits = logits.gather(1, targets[:, None]).squeeze(1)
    margins = target_logits - masked_logits.max(dim=1).values
    correct = pred_indices.reshape(-1) == targets
    if was_training:
        addition_model.train()

    count = int(numbers.size(0))
    number_count = max(normalized_mapping) + 1
    heatmap_total = torch.zeros(number_count, number_count, dtype=torch.float32)
    heatmap_correct = torch.zeros(number_count, number_count, dtype=torch.float32)
    confusion = torch.zeros(number_count, number_count, dtype=torch.float32)
    code_to_label = {code: label for label, code in normalized_mapping.items()}
    for row, is_correct, pred_code in zip(numbers.cpu(), correct.cpu(), pred_indices.cpu()):
        left, right, target = (int(value) for value in row.tolist())
        heatmap_total[left, right] += 1
        if bool(is_correct.item()):
            heatmap_correct[left, right] += 1
        pred_label = code_to_label.get(int(pred_code.item()), -1)
        if 0 <= pred_label < number_count:
            confusion[target, pred_label] += 1
    heatmap = torch.full((number_count, number_count), float("nan"))
    valid = heatmap_total > 0
    heatmap[valid] = heatmap_correct[valid] / heatmap_total[valid]

    ce = F.cross_entropy(logits, targets)
    mse = F.mse_loss(pred_vq, canonical_content[:, 2])
    l1 = F.l1_loss(pred_vq, canonical_content[:, 2])
    accuracy = float(correct.float().mean().item())
    return {
        "loss": float(ce.item()),
        "plus_loss": float(mse.item()),
        "plus_l1_loss": float(l1.item()),
        "raw_plus_loss": 0.0,
        "target_vq_ce_loss": float(ce.item()),
        "projector_recon_loss": 0.0,
        "symmetry_loss": 0.0,
        "commit_loss": 0.0,
        "code_accuracy": accuracy,
        "number_accuracy": accuracy,
        "count": count,
        "heatmap": heatmap.numpy(),
        "heatmap_total": heatmap_total.numpy(),
        "confusion": confusion.numpy(),
        "canonical_table_accuracy": accuracy,
        "canonical_table_ce": float(ce.item()),
        "canonical_table_min_target_probability": float(target_probs.min().item()),
        "canonical_table_min_logit_margin": float(margins.min().item()),
        "canonical_table_count": count,
    }


def _empty_eval_accumulators(number_count: int = 21) -> dict:
    return {
        "total": 0,
        "pred_code_correct": 0,
        "pred_number_correct": 0,
        "pred_fixed_number_correct": 0,
        "loss_total_sum": 0.0,
        "plus_loss_sum": 0.0,
        "plus_l1_loss_sum": 0.0,
        "raw_plus_loss_sum": 0.0,
        "ce_loss_sum": 0.0,
        "projector_recon_loss_sum": 0.0,
        "symmetry_loss_sum": 0.0,
        "commit_loss_sum": 0.0,
        "heatmap_correct": torch.zeros(number_count, number_count, dtype=torch.float32),
        "heatmap_total": torch.zeros(number_count, number_count, dtype=torch.float32),
        "confusion": torch.zeros(number_count, number_count, dtype=torch.float32),
    }


def _finalize_eval(acc: dict) -> Dict[str, object]:
    denom = max(acc["total"], 1)
    heatmap = torch.full_like(acc["heatmap_total"], float("nan"))
    valid = acc["heatmap_total"] > 0
    heatmap[valid] = acc["heatmap_correct"][valid] / acc["heatmap_total"][valid]
    pair_sample_counts = acc["heatmap_total"][valid]
    return {
        "loss": acc["loss_total_sum"] / denom,
        "plus_loss": acc["plus_loss_sum"] / denom,
        "plus_l1_loss": acc["plus_l1_loss_sum"] / denom,
        "raw_plus_loss": acc["raw_plus_loss_sum"] / denom,
        "target_vq_ce_loss": acc["ce_loss_sum"] / denom,
        "projector_recon_loss": acc["projector_recon_loss_sum"] / denom,
        "symmetry_loss": acc["symmetry_loss_sum"] / denom,
        "commit_loss": acc["commit_loss_sum"] / denom,
        "code_accuracy": acc["pred_code_correct"] / denom,
        "number_accuracy": acc["pred_number_correct"] / denom,
        "fixed_number_accuracy": acc["pred_fixed_number_correct"] / denom,
        "count": acc["total"],
        "evaluated_pair_count": int(valid.sum().item()),
        "pair_sample_count_min": (
            int(pair_sample_counts.min().item()) if pair_sample_counts.numel() else 0
        ),
        "pair_sample_count_max": (
            int(pair_sample_counts.max().item()) if pair_sample_counts.numel() else 0
        ),
        "heatmap": heatmap.numpy(),
        "heatmap_total": acc["heatmap_total"].numpy(),
        "confusion": acc["confusion"].numpy(),
    }


def _accumulate_addition_eval(
    acc: dict,
    *,
    addition_model,
    v3_wrapper,
    content_vq: torch.Tensor,
    target_indices: torch.Tensor,
    numbers: torch.Tensor,
    code_to_number: Dict[int, int],
    fixed_code_to_number: Dict[int, int] | None,
    use_symmetry: bool,
    plus_loss_weight: float,
    plus_l1_loss_weight: float,
    raw_plus_loss_weight: float,
    symmetry_loss_weight: float,
    pred_commit_loss_weight: float,
    target_vq_ce_loss_weight: float,
    target_vq_ce_temperature: float,
    target_vq_ce_mode: str,
    target_vq_soft_temperature: float,
    target_vq_soft_top_k: int,
    projector_recon_loss_weight: float,
) -> None:
    a = content_vq[:, 0]
    b = content_vq[:, 1]
    c = content_vq[:, 2]
    pred_raw, pred_vq, pred_indices, pred_commit = addition_model.plus_content(v3_wrapper, a, b)
    plus_loss = F.mse_loss(pred_vq, c)
    plus_l1_loss = F.l1_loss(pred_vq, c)
    raw_plus_loss = torch.zeros((), device=v3_wrapper.device)
    if raw_plus_loss_weight > 0 and pred_raw.shape == c.shape:
        raw_plus_loss = F.mse_loss(pred_raw, c)
    ce_loss = torch.zeros((), device=v3_wrapper.device)
    if target_vq_ce_loss_weight > 0:
        target_c_indices = target_indices[:, 2].reshape(-1)
        logits = addition_model.codebook_logits(
            v3_wrapper,
            pred_raw,
            temperature=target_vq_ce_temperature,
        )
        ce_loss = target_vq_cross_entropy(
            logits,
            c,
            target_c_indices,
            v3_wrapper,
            mode=target_vq_ce_mode,
            soft_temperature=target_vq_soft_temperature,
            soft_top_k=target_vq_soft_top_k,
        )
    projector_recon_loss = torch.zeros((), device=v3_wrapper.device)
    if projector_recon_loss_weight > 0:
        projector_recon_loss = addition_model.projector_recon_loss(content_vq.reshape(-1, content_vq.size(-1)))
    symmetry_loss = torch.zeros((), device=v3_wrapper.device)
    symmetry_commit = torch.zeros((), device=v3_wrapper.device)
    if use_symmetry:
        symmetry_loss, symmetry_commit = full_symmetry_loss(addition_model, v3_wrapper, a, b, c)
    commit_loss = pred_commit + symmetry_commit
    total_loss = (
        plus_loss_weight * plus_loss
        + plus_l1_loss_weight * plus_l1_loss
        + raw_plus_loss_weight * raw_plus_loss
        + target_vq_ce_loss_weight * ce_loss
        + projector_recon_loss_weight * projector_recon_loss
        + symmetry_loss_weight * symmetry_loss
        + pred_commit_loss_weight * commit_loss
    )

    batch_size = content_vq.size(0)
    acc["total"] += batch_size
    acc["loss_total_sum"] += float(total_loss.item()) * batch_size
    acc["plus_loss_sum"] += float(plus_loss.item()) * batch_size
    acc["plus_l1_loss_sum"] += float(plus_l1_loss.item()) * batch_size
    acc["raw_plus_loss_sum"] += float(raw_plus_loss.item()) * batch_size
    acc["ce_loss_sum"] += float(ce_loss.item()) * batch_size
    acc["projector_recon_loss_sum"] += float(projector_recon_loss.item()) * batch_size
    acc["symmetry_loss_sum"] += float(symmetry_loss.item()) * batch_size
    acc["commit_loss_sum"] += float(commit_loss.item()) * batch_size

    target_c_indices = target_indices[:, 2].reshape_as(pred_indices)
    code_correct = (pred_indices == target_c_indices).detach().cpu()
    acc["pred_code_correct"] += int(code_correct.sum().item())

    pred_numbers = _indices_to_numbers(pred_indices, code_to_number).to(numbers.device)
    target_numbers = numbers[:, 2].reshape_as(pred_numbers)
    number_correct = pred_numbers == target_numbers
    acc["pred_number_correct"] += int(number_correct.sum().item())

    fixed_mapping = code_to_number if fixed_code_to_number is None else fixed_code_to_number
    fixed_pred_numbers = _indices_to_numbers(pred_indices, fixed_mapping).to(numbers.device)
    fixed_number_correct = fixed_pred_numbers == target_numbers
    acc["pred_fixed_number_correct"] += int(fixed_number_correct.sum().item())

    for i in range(batch_size):
        left = int(numbers[i, 0].item())
        right = int(numbers[i, 1].item())
        target = int(target_numbers[i].item())
        pred = int(pred_numbers[i].item())
        acc["heatmap_total"][left, right] += 1
        if bool(number_correct[i].item()):
            acc["heatmap_correct"][left, right] += 1
        if 0 <= pred < acc["confusion"].size(1):
            acc["confusion"][target, pred] += 1


@torch.no_grad()
def evaluate_loader(
    addition_model,
    v3_wrapper,
    loader,
    code_to_number: Dict[int, int],
    use_symmetry: bool,
    plus_loss_weight: float,
    raw_plus_loss_weight: float,
    symmetry_loss_weight: float,
    pred_commit_loss_weight: float,
    target_vq_ce_loss_weight: float = 0.0,
    target_vq_ce_temperature: float = 1.0,
    target_vq_ce_mode: str = "hard",
    target_vq_soft_temperature: float = 1.0,
    target_vq_soft_top_k: int = 0,
    projector_recon_loss_weight: float = 0.0,
    plus_l1_loss_weight: float = 0.0,
    fixed_code_to_number: Dict[int, int] | None = None,
    triplet_self_recon_loss_weight: float = 0.0,
    number_count: int = 21,
) -> Dict[str, object]:
    addition_model.eval()
    acc = _empty_eval_accumulators(number_count=number_count)
    triplet_recon_total = 0.0
    triplet_recon_count = 0

    for batch in loader:
        images = batch["images"].to(v3_wrapper.device, non_blocking=True)
        numbers = batch["numbers"].to(v3_wrapper.device, non_blocking=True)
        if addition_model.uses_native_vq:
            _, emb_s, decoder_content_vq, content_vq, target_indices, _ = (
                v3_wrapper.encode_and_quantize_native(images, freeze_codebook=True)
            )
        else:
            _, emb_s, content_vq, target_indices, _ = v3_wrapper.encode_and_quantize(
                images, freeze_codebook=True
            )
            decoder_content_vq = content_vq
        if float(triplet_self_recon_loss_weight) > 0.0:
            reconstructed = v3_wrapper.reconstruct(decoder_content_vq, emb_s)
            triplet_recon = F.mse_loss(reconstructed, images)
            batch_size = int(images.size(0))
            triplet_recon_total += float(triplet_recon.item()) * batch_size
            triplet_recon_count += batch_size
        _accumulate_addition_eval(
            acc,
            addition_model=addition_model,
            v3_wrapper=v3_wrapper,
            content_vq=content_vq,
            target_indices=target_indices,
            numbers=numbers,
            code_to_number=code_to_number,
            fixed_code_to_number=fixed_code_to_number,
            use_symmetry=use_symmetry,
            plus_loss_weight=plus_loss_weight,
            plus_l1_loss_weight=plus_l1_loss_weight,
            raw_plus_loss_weight=raw_plus_loss_weight,
            symmetry_loss_weight=symmetry_loss_weight,
            pred_commit_loss_weight=pred_commit_loss_weight,
            target_vq_ce_loss_weight=target_vq_ce_loss_weight,
            target_vq_ce_temperature=target_vq_ce_temperature,
            target_vq_ce_mode=target_vq_ce_mode,
            target_vq_soft_temperature=target_vq_soft_temperature,
            target_vq_soft_top_k=target_vq_soft_top_k,
            projector_recon_loss_weight=projector_recon_loss_weight,
        )

    result = _finalize_eval(acc)
    triplet_recon_loss = triplet_recon_total / max(triplet_recon_count, 1)
    result["triplet_self_recon_loss"] = triplet_recon_loss
    result["loss"] += float(triplet_self_recon_loss_weight) * triplet_recon_loss
    return result


@torch.no_grad()
def evaluate_fixed_codes(
    addition_model,
    v3_wrapper,
    fixed_codes: dict,
    code_to_number: Dict[int, int],
    use_symmetry: bool,
    plus_loss_weight: float,
    raw_plus_loss_weight: float,
    symmetry_loss_weight: float,
    pred_commit_loss_weight: float,
    target_vq_ce_loss_weight: float = 0.0,
    target_vq_ce_temperature: float = 1.0,
    target_vq_ce_mode: str = "hard",
    target_vq_soft_temperature: float = 1.0,
    target_vq_soft_top_k: int = 0,
    projector_recon_loss_weight: float = 0.0,
    batch_size: int = 128,
    plus_l1_loss_weight: float = 0.0,
    fixed_code_to_number: Dict[int, int] | None = None,
    number_count: int = 21,
) -> Dict[str, object]:
    addition_model.eval()
    acc = _empty_eval_accumulators(number_count=number_count)
    total = int(fixed_codes["content_vq"].size(0))
    for start in range(0, total, batch_size):
        stop = min(start + batch_size, total)
        content_vq = fixed_codes["content_vq"][start:stop].to(v3_wrapper.device, non_blocking=True)
        target_indices = fixed_codes["target_indices"][start:stop].to(v3_wrapper.device, non_blocking=True)
        numbers = fixed_codes["numbers"][start:stop].to(v3_wrapper.device, non_blocking=True)
        _accumulate_addition_eval(
            acc,
            addition_model=addition_model,
            v3_wrapper=v3_wrapper,
            content_vq=content_vq,
            target_indices=target_indices,
            numbers=numbers,
            code_to_number=code_to_number,
            fixed_code_to_number=fixed_code_to_number,
            use_symmetry=use_symmetry,
            plus_loss_weight=plus_loss_weight,
            plus_l1_loss_weight=plus_l1_loss_weight,
            raw_plus_loss_weight=raw_plus_loss_weight,
            symmetry_loss_weight=symmetry_loss_weight,
            pred_commit_loss_weight=pred_commit_loss_weight,
            target_vq_ce_loss_weight=target_vq_ce_loss_weight,
            target_vq_ce_temperature=target_vq_ce_temperature,
            target_vq_ce_mode=target_vq_ce_mode,
            target_vq_soft_temperature=target_vq_soft_temperature,
            target_vq_soft_top_k=target_vq_soft_top_k,
            projector_recon_loss_weight=projector_recon_loss_weight,
        )
    result = _finalize_eval(acc)
    result["triplet_self_recon_loss"] = 0.0
    return result


@torch.no_grad()
def evaluate_v3_reconstruction(v3_wrapper, loader) -> Dict[str, object]:
    was_training = v3_wrapper.model.training
    v3_wrapper.eval()
    total = 0
    loss_sum = 0.0
    for batch in loader:
        images = batch["images"].to(v3_wrapper.device, non_blocking=True)
        _, emb_s, content_vq, _, _ = v3_wrapper.encode_and_quantize(images, freeze_codebook=True)
        recon = v3_wrapper.reconstruct(content_vq, emb_s)
        batch_loss = F.mse_loss(recon, images)
        batch_size = int(images.size(0))
        total += batch_size
        loss_sum += float(batch_loss.item()) * batch_size
    if was_training:
        v3_wrapper.train()
    return {
        "v3_recon_loss": loss_sum / max(total, 1),
        "count": total,
    }
