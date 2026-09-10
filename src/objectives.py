from __future__ import annotations

from contextlib import contextmanager
from dataclasses import dataclass

import torch
import torch.nn.functional as F

from .eval import target_vq_cross_entropy
from .plus_model import directional_addition_losses, full_symmetry_loss


@contextmanager
def frozen_module_parameters(module: torch.nn.Module):
    """Freeze module parameters temporarily while preserving input gradients."""
    flags = [parameter.requires_grad for parameter in module.parameters()]
    try:
        for parameter in module.parameters():
            parameter.requires_grad_(False)
        yield
    finally:
        for parameter, requires_grad in zip(module.parameters(), flags):
            parameter.requires_grad_(requires_grad)


def triplet_self_reconstruction_loss(
    v3_wrapper,
    content_vq: torch.Tensor,
    style_embedding: torch.Tensor,
    images: torch.Tensor,
) -> torch.Tensor:
    """Reconstruct observed triplet images from their own content and style."""
    if content_vq.ndim < 3 or style_embedding.ndim != content_vq.ndim:
        raise ValueError("Triplet content/style must have shape [..., 3, dim].")
    leading_dims = content_vq.ndim - 2
    content_vq = content_vq.reshape(-1, *content_vq.shape[-2:])
    style_embedding = style_embedding.reshape(-1, *style_embedding.shape[-2:])
    images = images.reshape(-1, *images.shape[leading_dims:])
    reconstructed = v3_wrapper.reconstruct(content_vq, style_embedding)
    return F.mse_loss(reconstructed, images)


def triplet_v3_structure_losses(
    v3_wrapper,
    v3_loss_fn,
    raw_content: torch.Tensor,
    content_vq: torch.Tensor,
    style_embedding: torch.Tensor,
    images: torch.Tensor,
    *,
    reconstruct: bool,
) -> dict[str, torch.Tensor]:
    """Apply native V3 geometry to same-style three-fragment samples."""
    if raw_content.ndim < 3 or content_vq.shape != raw_content.shape:
        raise ValueError(
            "Triplet raw/quantized content must have matching [..., 3, dim] shapes."
        )
    if style_embedding.ndim != raw_content.ndim or raw_content.size(-2) != 3:
        raise ValueError("Triplet content/style must have shape [..., 3, dim].")
    leading_dims = raw_content.ndim - 2
    raw_content = raw_content.reshape(-1, *raw_content.shape[-2:])
    content_vq = content_vq.reshape(-1, *content_vq.shape[-2:])
    style_embedding = style_embedding.reshape(-1, *style_embedding.shape[-2:])
    images = images.reshape(-1, *images.shape[leading_dims:])
    reconstructed = (
        v3_wrapper.reconstruct(content_vq, style_embedding)
        if reconstruct
        else images.detach()
    )
    return v3_loss_fn.compute_loss(
        reconstructed,
        raw_content,
        content_vq,
        raw_content.new_zeros(()),
        style_embedding,
        images,
    )


def ood_self_reconstruction_loss(
    v3,
    page_vq: torch.Tensor,
    page_style: torch.Tensor,
    page_images: torch.Tensor,
) -> torch.Tensor:
    """Reconstruct every OOD page fragment while freezing decoder parameters."""
    with frozen_module_parameters(v3.model.decoder):
        reconstructed = v3.reconstruct(page_vq, page_style.detach())
    return F.mse_loss(reconstructed, page_images)


def predicted_image_reconstruction_loss(
    v3,
    pred_vq: torch.Tensor,
    target_style: torch.Tensor,
    target_images: torch.Tensor,
) -> torch.Tensor:
    """Decode predicted content with observed target style through a frozen decoder."""
    with frozen_module_parameters(v3.model.decoder):
        reconstructed = v3.reconstruct(
            pred_vq.unsqueeze(1), target_style.detach().unsqueeze(1)
        ).squeeze(1)
    return F.mse_loss(reconstructed, target_images)


def combine_ood_objective(
    arithmetic,
    self_reconstruction,
    predicted_image_reconstruction,
    *,
    self_recon_weight: float,
    predicted_image_recon_weight: float,
):
    """Compatibility helper for the three original AGUSA objective terms."""
    return (
        arithmetic
        + float(self_recon_weight) * self_reconstruction
        + float(predicted_image_recon_weight) * predicted_image_reconstruction
    )


def adaptation_prediction_losses(
    raw_pred: torch.Tensor,
    pred_vq: torch.Tensor,
    target_vq: torch.Tensor,
    target_indices: torch.Tensor,
    *,
    loss_mode: str,
    mse_weight: float,
    l1_weight: float,
    target_grad_weight: float,
    target_vq_ce_weight: float,
) -> dict[str, torch.Tensor]:
    """Build an adaptation prediction objective with explicit gradient boundaries."""
    if loss_mode == "embedding_distance":
        losses = directional_addition_losses(
            pred_vq,
            target_vq,
            mse_weight=mse_weight,
            l1_weight=l1_weight,
            target_grad_weight=target_grad_weight,
        )
        zero = pred_vq.new_zeros(())
        return {
            **losses,
            "target_vq_ce_loss": zero,
            "weighted_target_vq_ce_loss": zero,
        }
    if loss_mode != "target_vq_ce":
        raise ValueError(
            "loss_mode must be 'embedding_distance' or 'target_vq_ce', "
            f"got {loss_mode!r}."
        )
    if raw_pred.ndim != 2:
        raise ValueError(
            "target_vq_ce requires [batch, code] logits, "
            f"got shape {tuple(raw_pred.shape)}."
        )
    target_indices = target_indices.detach().reshape(-1).long()
    if raw_pred.size(0) != target_indices.numel():
        raise ValueError(
            "target_vq_ce logits and target indices have different batch sizes: "
            f"{raw_pred.size(0)} vs {target_indices.numel()}."
        )
    target_vq_ce_loss = F.cross_entropy(raw_pred, target_indices)
    weighted_target_vq_ce_loss = float(target_vq_ce_weight) * target_vq_ce_loss
    zero = pred_vq.new_zeros(())
    return {
        "pred_mse": zero,
        "pred_l1": zero,
        "target_mse": zero,
        "target_l1": zero,
        "pred_loss": weighted_target_vq_ce_loss,
        "target_loss": zero,
        "target_vq_ce_loss": target_vq_ce_loss,
        "weighted_target_vq_ce_loss": weighted_target_vq_ce_loss,
    }


@dataclass
class AdditionObjective:
    pred_raw: torch.Tensor
    pred_vq: torch.Tensor
    pred_indices: torch.Tensor
    pred_mse: torch.Tensor
    pred_l1: torch.Tensor
    target_mse: torch.Tensor
    target_l1: torch.Tensor
    pred_direction: torch.Tensor
    target_direction: torch.Tensor
    raw_mse: torch.Tensor
    target_vq_ce: torch.Tensor
    projector_reconstruction: torch.Tensor
    symmetry: torch.Tensor
    commitment: torch.Tensor
    prediction_objective: torch.Tensor
    total: torch.Tensor


def compute_addition_objective(
    *,
    addition_model,
    v3,
    a: torch.Tensor,
    b: torch.Tensor,
    c: torch.Tensor,
    target_indices: torch.Tensor,
    projector_content: torch.Tensor,
    mse_weight: float,
    l1_weight: float,
    target_grad_weight: float,
    target_mse_weight: float | None,
    target_l1_weight: float | None,
    raw_mse_weight: float,
    target_vq_ce_weight: float,
    target_vq_ce_temperature: float,
    target_vq_ce_mode: str,
    target_vq_soft_temperature: float,
    target_vq_soft_top_k: int,
    projector_recon_weight: float,
    symmetry_weight: float,
    commitment_weight: float,
    use_symmetry: bool,
    update_codebook: bool,
    codebook_ema_weight: float | None,
) -> AdditionObjective:
    """Run the addition forward path and compose every configured loss term."""
    zero = c.new_zeros(())
    pred_raw, pred_vq, pred_indices, pred_commit = addition_model.plus_content(
        v3,
        a,
        b,
        freeze_codebook=not update_codebook,
        ema_update_weight=codebook_ema_weight,
    )
    directional = directional_addition_losses(
        pred_vq,
        c,
        mse_weight=mse_weight,
        l1_weight=l1_weight,
        target_grad_weight=target_grad_weight,
        target_mse_weight=target_mse_weight,
        target_l1_weight=target_l1_weight,
    )
    raw_mse = (
        F.mse_loss(pred_raw, c.detach())
        if raw_mse_weight > 0.0 and pred_raw.shape == c.shape
        else zero
    )
    ce = zero
    if target_vq_ce_weight > 0.0:
        logits = addition_model.codebook_logits(
            v3, pred_raw, temperature=target_vq_ce_temperature
        )
        ce = target_vq_cross_entropy(
            logits,
            c.detach(),
            target_indices[:, 2].reshape(-1),
            v3,
            mode=target_vq_ce_mode,
            soft_temperature=target_vq_soft_temperature,
            soft_top_k=target_vq_soft_top_k,
        )
    projector_reconstruction = (
        addition_model.projector_recon_loss(
            projector_content.reshape(-1, projector_content.size(-1))
        )
        if projector_recon_weight > 0.0
        else zero
    )
    symmetry = zero
    symmetry_commit = zero
    if use_symmetry:
        symmetry, symmetry_commit = full_symmetry_loss(
            addition_model, v3, a, b, c.detach()
        )
    commitment = pred_commit + symmetry_commit
    prediction_objective = (
        directional["pred_loss"]
        + float(raw_mse_weight) * raw_mse
        + float(target_vq_ce_weight) * ce
        + float(projector_recon_weight) * projector_reconstruction
        + float(symmetry_weight) * symmetry
        + float(commitment_weight) * commitment
    )
    total = prediction_objective + directional["target_loss"]
    return AdditionObjective(
        pred_raw=pred_raw,
        pred_vq=pred_vq,
        pred_indices=pred_indices,
        pred_mse=directional["pred_mse"],
        pred_l1=directional["pred_l1"],
        target_mse=directional["target_mse"],
        target_l1=directional["target_l1"],
        pred_direction=directional["pred_loss"],
        target_direction=directional["target_loss"],
        raw_mse=raw_mse,
        target_vq_ce=ce,
        projector_reconstruction=projector_reconstruction,
        symmetry=symmetry,
        commitment=commitment,
        prediction_objective=prediction_objective,
        total=total,
    )
