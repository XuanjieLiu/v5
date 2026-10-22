from __future__ import annotations

from dataclasses import dataclass
from typing import Mapping

import torch
import torch.nn.functional as F

from ..objectives import (
    adaptation_prediction_losses,
    ood_self_reconstruction_loss,
    predicted_image_reconstruction_loss,
    triplet_self_reconstruction_loss,
    triplet_v3_structure_losses,
)
from ..plus_model import scheduled_target_grad_weight
from .common import encode_with_vq_ste, gather_page_triplet_values, sample_page_addition_positions


def should_update_ood_codebook(config: Mapping[str, object], step: int) -> bool:
    if not bool(config.get("ood_update_codebook", False)):
        return False
    start = int(config.get("ood_codebook_update_start_step", 0))
    interval = max(int(config.get("ood_codebook_update_interval", 1)), 1)
    return step >= start and (step - start) % interval == 0


@dataclass(frozen=True)
class AdaptationBatchConfig:
    mode: str
    prediction_loss: str
    triplets_per_page: int
    mse_weight: float
    l1_weight: float
    target_grad_weight: float
    target_grad_start_step: int
    target_grad_warmup_steps: int
    target_vq_ce_weight: float
    ood_self_recon_weight: float
    predicted_image_recon_weight: float
    triplet_self_recon_weight: float
    triplet_v3_structure_weight: float
    update_codebook: bool
    codebook_ema_weight: float | None
    pred_commit_weight: float = 0.0

    @classmethod
    def from_config(cls, config: Mapping[str, object], step: int):
        update_codebook = should_update_ood_codebook(config, step)
        return cls(
            mode=str(config["adaptation_mode"]),
            prediction_loss=str(config["adaptation_prediction_loss"]),
            triplets_per_page=int(config["addition_triplets_per_page"]),
            mse_weight=float(config["plus_loss_weight"]),
            l1_weight=float(config["plus_l1_loss_weight"]),
            target_grad_weight=float(config["target_grad_weight"]),
            target_grad_start_step=int(config["target_grad_start_step"]),
            target_grad_warmup_steps=int(config["target_grad_warmup_steps"]),
            target_vq_ce_weight=float(config["target_vq_ce_loss_weight"]),
            ood_self_recon_weight=float(config["ood_self_recon_loss_weight"]),
            predicted_image_recon_weight=float(
                config["predicted_image_recon_loss_weight"]
            ),
            triplet_self_recon_weight=float(
                config["triplet_self_recon_loss_weight"]
            ),
            triplet_v3_structure_weight=float(
                config["triplet_v3_structure_loss_weight"]
            ),
            update_codebook=update_codebook,
            codebook_ema_weight=(
                float(config.get("ood_codebook_ema_update_weight", 1.0))
                if update_codebook
                else None
            ),
            pred_commit_weight=float(config.get("pred_commit_loss_weight", 0.0)),
        )


@dataclass
class AdaptationBatchOutput:
    """All raw and weighted losses produced by one OOD page batch."""

    total: torch.Tensor
    arithmetic: torch.Tensor
    reconstruction: torch.Tensor
    ood_self_reconstruction: torch.Tensor
    weighted_ood_self_reconstruction: torch.Tensor
    predicted_image_reconstruction: torch.Tensor
    weighted_predicted_image_reconstruction: torch.Tensor
    triplet_self_reconstruction: torch.Tensor
    weighted_triplet_self_reconstruction: torch.Tensor
    triplet_v3_structure: torch.Tensor
    weighted_triplet_v3_structure: torch.Tensor
    triplet_v3_content: torch.Tensor
    triplet_v3_style: torch.Tensor
    triplet_v3_sample: torch.Tensor
    triplet_v3_fragment: torch.Tensor
    pred_mse: torch.Tensor
    pred_l1: torch.Tensor
    pred_direction: torch.Tensor
    target_mse: torch.Tensor
    target_l1: torch.Tensor
    target_direction: torch.Tensor
    target_vq_ce: torch.Tensor
    weighted_target_vq_ce: torch.Tensor
    effective_target_grad_weight: float
    codebook_update_enabled: bool
    codebook_ema_weight: float | None
    pred_commitment: torch.Tensor
    weighted_pred_commitment: torch.Tensor

    def metric_values(self) -> dict[str, float]:
        value = lambda tensor: float(tensor.detach().item())
        return {
            "optim_pred_commit_loss": value(self.pred_commitment),
            "optim_weighted_pred_commit_loss": value(self.weighted_pred_commitment),
            "optim_weighted_arithmetic_loss": value(self.arithmetic),
            "optim_recon_loss": value(self.reconstruction),
            "optim_ood_self_recon_loss": value(self.ood_self_reconstruction),
            "optim_weighted_ood_self_recon_loss": value(
                self.weighted_ood_self_reconstruction
            ),
            "optim_predicted_image_recon_loss": value(
                self.predicted_image_reconstruction
            ),
            "optim_weighted_predicted_image_recon_loss": value(
                self.weighted_predicted_image_reconstruction
            ),
            "optim_triplet_self_recon_loss": value(self.triplet_self_reconstruction),
            "optim_weighted_triplet_self_recon_loss": value(
                self.weighted_triplet_self_reconstruction
            ),
            "optim_triplet_v3_structure_loss": value(self.triplet_v3_structure),
            "optim_weighted_triplet_v3_structure_loss": value(
                self.weighted_triplet_v3_structure
            ),
            "optim_triplet_v3_content_loss": value(self.triplet_v3_content),
            "optim_triplet_v3_style_loss": value(self.triplet_v3_style),
            "optim_triplet_v3_sample_loss": value(self.triplet_v3_sample),
            "optim_triplet_v3_fragment_loss": value(self.triplet_v3_fragment),
            "optim_pred_mse_loss": value(self.pred_mse),
            "optim_pred_l1_loss": value(self.pred_l1),
            "optim_pred_direction_loss": value(self.pred_direction),
            "optim_target_vq_ce_loss": value(self.target_vq_ce),
            "optim_weighted_target_vq_ce_loss": value(self.weighted_target_vq_ce),
            "optim_target_mse_loss": value(self.target_mse),
            "optim_target_l1_loss": value(self.target_l1),
            "optim_target_direction_loss": value(self.target_direction),
            "effective_target_grad_weight": self.effective_target_grad_weight,
            "optim_ood_codebook_update_enabled": float(
                self.codebook_update_enabled
            ),
            "optim_ood_codebook_ema_update_weight": float(
                self.codebook_ema_weight or 0.0
            ),
        }


def forward_adaptation_batch(
    *,
    v3,
    addition_model,
    batch: Mapping[str, torch.Tensor],
    triplets: torch.Tensor,
    config: AdaptationBatchConfig,
    step: int,
    device: torch.device,
    v3_loss_fn=None,
) -> AdaptationBatchOutput:
    """Run one OOD page through the selected AGUSA adaptation pipeline."""
    images = batch["images"].to(device, non_blocking=True)
    labels = batch["content_labels"].to(device, non_blocking=True)
    raw_content, style, page_vq, page_indices = encode_with_vq_ste(
        v3,
        images,
        freeze_codebook=not config.update_codebook,
        ema_update_weight=config.codebook_ema_weight,
    )
    zero = page_vq.new_zeros(())
    values = {
        "pred_commitment": zero,
        "weighted_pred_commitment": zero,
        "arithmetic": zero,
        "reconstruction": zero,
        "ood_self_reconstruction": zero,
        "weighted_ood_self_reconstruction": zero,
        "predicted_image_reconstruction": zero,
        "weighted_predicted_image_reconstruction": zero,
        "triplet_self_reconstruction": zero,
        "weighted_triplet_self_reconstruction": zero,
        "triplet_v3_structure": zero,
        "weighted_triplet_v3_structure": zero,
        "triplet_v3_content": zero,
        "triplet_v3_style": zero,
        "triplet_v3_sample": zero,
        "triplet_v3_fragment": zero,
        "pred_mse": zero,
        "pred_l1": zero,
        "pred_direction": zero,
        "target_mse": zero,
        "target_l1": zero,
        "target_direction": zero,
        "target_vq_ce": zero,
        "weighted_target_vq_ce": zero,
    }
    effective_target_weight = 0.0

    if config.mode == "recon_only":
        reconstructed = v3.reconstruct(page_vq, style.detach())
        values["reconstruction"] = F.mse_loss(reconstructed, images)
        total = values["reconstruction"]
    else:
        _, positions = sample_page_addition_positions(
            content_labels=labels,
            triplets=triplets,
            triplets_per_page=config.triplets_per_page,
        )
        gathered_content = gather_page_triplet_values(page_vq, positions)
        content_vq = gathered_content.reshape(-1, 3, page_vq.size(-1))
        gathered_indices = gather_page_triplet_values(page_indices, positions).reshape(
            -1, 3
        )
        raw_pred, pred_vq, _, pred_commit = addition_model.plus_content(
            v3,
            content_vq[:, 0],
            content_vq[:, 1],
            freeze_codebook=not config.update_codebook,
            ema_update_weight=config.codebook_ema_weight,
        )
        if config.mode == "bifoa":
            effective_target_weight = scheduled_target_grad_weight(
                config.target_grad_weight,
                step,
                config.target_grad_start_step,
                config.target_grad_warmup_steps,
            )
        prediction = adaptation_prediction_losses(
            raw_pred,
            pred_vq,
            content_vq[:, 2],
            gathered_indices[:, 2],
            loss_mode=config.prediction_loss,
            mse_weight=config.mse_weight,
            l1_weight=config.l1_weight,
            target_grad_weight=effective_target_weight,
            target_vq_ce_weight=config.target_vq_ce_weight,
        )
        values.update(
            pred_mse=prediction["pred_mse"],
            pred_l1=prediction["pred_l1"],
            pred_direction=prediction["pred_loss"],
            target_mse=prediction["target_mse"],
            target_l1=prediction["target_l1"],
            target_direction=prediction["target_loss"],
            target_vq_ce=prediction["target_vq_ce_loss"],
            weighted_target_vq_ce=prediction["weighted_target_vq_ce_loss"],
        )
        values["arithmetic"] = (
            values["pred_direction"] + values["target_direction"]
        )
        values["pred_commitment"] = pred_commit
        values["weighted_pred_commitment"] = config.pred_commit_weight * pred_commit
        values["arithmetic"] = values["arithmetic"] + values["weighted_pred_commitment"]

        if config.ood_self_recon_weight > 0.0:
            values["ood_self_reconstruction"] = ood_self_reconstruction_loss(
                v3, page_vq, style, images
            )
            values["weighted_ood_self_reconstruction"] = (
                config.ood_self_recon_weight * values["ood_self_reconstruction"]
            )

        needs_triplet_images = any(
            weight > 0.0
            for weight in (
                config.predicted_image_recon_weight,
                config.triplet_self_recon_weight,
                config.triplet_v3_structure_weight,
            )
        )
        gathered_styles = gathered_images = None
        if needs_triplet_images:
            gathered_styles = gather_page_triplet_values(style, positions)
            gathered_images = gather_page_triplet_values(images, positions)

        if config.predicted_image_recon_weight > 0.0:
            values["predicted_image_reconstruction"] = (
                predicted_image_reconstruction_loss(
                    v3,
                    pred_vq,
                    gathered_styles[:, :, 2].reshape(-1, style.size(-1)),
                    gathered_images[:, :, 2].reshape(-1, *images.shape[2:]),
                )
            )
            values["weighted_predicted_image_reconstruction"] = (
                config.predicted_image_recon_weight
                * values["predicted_image_reconstruction"]
            )

        triplet_v3 = None
        if config.triplet_v3_structure_weight > 0.0:
            if v3_loss_fn is None:
                raise ValueError(
                    "v3_loss_fn is required for triplet V3 structure loss."
                )
            triplet_v3 = triplet_v3_structure_losses(
                v3,
                v3_loss_fn,
                gather_page_triplet_values(raw_content, positions),
                gathered_content,
                gathered_styles,
                gathered_images,
                reconstruct=config.triplet_self_recon_weight > 0.0,
            )
            values.update(
                triplet_v3_structure=triplet_v3["v3_loss"],
                triplet_v3_content=triplet_v3["content_loss"],
                triplet_v3_style=triplet_v3["style_loss"],
                triplet_v3_sample=triplet_v3["sample_loss"],
                triplet_v3_fragment=triplet_v3["fragment_loss"],
            )
            values["weighted_triplet_v3_structure"] = (
                config.triplet_v3_structure_weight
                * values["triplet_v3_structure"]
            )

        if config.triplet_self_recon_weight > 0.0:
            values["triplet_self_reconstruction"] = (
                triplet_v3["recon_loss"]
                if triplet_v3 is not None
                else triplet_self_reconstruction_loss(
                    v3, gathered_content, gathered_styles, gathered_images
                )
            )
            values["weighted_triplet_self_reconstruction"] = (
                config.triplet_self_recon_weight
                * values["triplet_self_reconstruction"]
            )

        total = (
            values["arithmetic"]
            + values["weighted_ood_self_reconstruction"]
            + values["weighted_predicted_image_reconstruction"]
            + values["weighted_triplet_self_reconstruction"]
            + values["weighted_triplet_v3_structure"]
        )

    return AdaptationBatchOutput(
        total=total,
        effective_target_grad_weight=effective_target_weight,
        codebook_update_enabled=config.update_codebook,
        codebook_ema_weight=config.codebook_ema_weight,
        **values,
    )
