"""Frozen codeRecon regularization of the existing V3 fine-tuning stream."""
import torch

from ..data import enumerate_int_triplets
from ..eval import evaluate_label_majority_code_arithmetic
from ..plus_model import directional_addition_losses
from .v3_finetuning import iter_finetune_eval_batches


def build_finetune_teacher(v3, config):
    from ..adapt import build_teacher_addition_model, sha256_file
    from ..train import resolve_path

    # Loading an extra network must not change baseline RNG/data order.
    devices = [v3.device.index or 0] if v3.device.type == "cuda" else []
    with torch.random.fork_rng(devices=devices):
        model, teacher_config, metadata = build_teacher_addition_model(
            v3, config["source_plus_checkpoint"])
    if model.prediction_mode != "content":
        raise ValueError("Frozen-operator fine-tuning requires a codeRecon content teacher")
    source = teacher_config.get("resolved_v3_checkpoint") or teacher_config.get("v3_checkpoint")
    if not source or sha256_file(resolve_path(source)) != config["resolved_v3_checkpoint_sha256"]:
        raise ValueError("Teacher and fine-tuning V3 must share the exact source checkpoint")
    if teacher_config.get("content_symbols") != config["content_symbols"]:
        raise ValueError("Teacher and fine-tuning symbol order must match")
    config["resolved_teacher"] = metadata
    return model


def frozen_operator_loss(v3, teacher, content_vq, config):
    """No labels/style/decoder; frozen weights still differentiate w.r.t. inputs."""
    if content_vq.ndim != 3 or content_vq.size(1) != 3:
        raise ValueError("Arithmetic requires already selected [B,3,D] image codes")
    teacher.eval()
    _, predicted, indices, commitment = teacher.plus_content(
        v3, content_vq[:, 0], content_vq[:, 1], freeze_codebook=True)
    losses = directional_addition_losses(
        predicted, content_vq[:, 2], mse_weight=1.0, l1_weight=0.0,
        target_grad_weight=float(config["target_grad_weight"]))
    weight = float(config["plus_loss_weight"])
    return {
        "pred_mse_loss": losses["pred_mse"],
        "target_mse_loss": losses["target_mse"],
        "pred_direction_loss": weight * losses["pred_loss"],
        "target_direction_loss": weight * losses["target_loss"],
        "raw_arithmetic_loss": losses["pred_loss"] + losses["target_loss"],
        "weighted_arithmetic_loss": weight * (losses["pred_loss"] + losses["target_loss"]),
        "pred_commit_loss": commitment,  # Diagnostic only; no extra attraction to wrong atoms.
    }, indices


def encoder_gradient_diagnostics(v3, v3_loss, arithmetic_loss):
    params = [p for p in v3.model.encoder.parameters() if p.requires_grad]

    def norm(loss):
        grads = torch.autograd.grad(loss, params, retain_graph=True, allow_unused=True)
        return sum(float(g.detach().double().square().sum()) for g in grads if g is not None) ** .5

    base, addition = norm(v3_loss), norm(arithmetic_loss)
    return {"optim_v3_encoder_grad_norm": base, "optim_arithmetic_encoder_grad_norm": addition,
            "optim_arithmetic_to_v3_grad_ratio": addition / max(base, 1e-12)}


@torch.no_grad()
def evaluate_frozen_operator(v3, teacher, loader, config, mapping, fixed_mapping):
    from ..adapt import addition_accuracy_metrics, mapping_to_int_labels

    v3.eval()
    teacher.eval()
    current = mapping_to_int_labels(mapping)
    totals, counts, pairs = {}, dict(number_correct=0, fixed_number_correct=0,
                                    exact_code_correct=0, count=0), set()
    for batch in iter_finetune_eval_batches(loader, config):
        images = batch["images"].to(v3.device, non_blocking=True)
        _, _, codes, target_indices, _ = v3.encode_and_quantize(images, freeze_codebook=True)
        losses, predicted_indices = frozen_operator_loss(v3, teacher, codes, config)
        size = len(images)
        for key, value in losses.items():
            totals[key] = totals.get(key, 0.0) + size * float(value)
        numbers = batch["sampled_numbers"]
        observed = addition_accuracy_metrics(predicted_indices, target_indices[:, 2], numbers[:, 2],
                                             current, fixed_mapping)
        for key in counts:
            counts[key] += observed[key]
        pairs.update(tuple(row[:2]) for row in numbers.tolist())
    count = counts["count"]
    if not count:
        raise ValueError("Empty arithmetic validation stream")
    result = {key: value / count for key, value in totals.items()}
    result.update(addition_number_accuracy=counts["number_correct"] / count,
                  addition_fixed_number_accuracy=counts["fixed_number_correct"] / count,
                  addition_exact_code_accuracy=counts["exact_code_correct"] / count,
                  addition_count=count, addition_unique_pair_count=len(pairs))
    result.update(evaluate_label_majority_code_arithmetic(
        addition_model=teacher, v3_wrapper=v3,
        triplets=enumerate_int_triplets(0, len(config["content_symbols"]) - 1),
        label_to_code=mapping["label_to_code"]))
    return result
