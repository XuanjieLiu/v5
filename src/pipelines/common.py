from __future__ import annotations

from dataclasses import dataclass

import torch


@dataclass
class V3PageForward:
    """Named outputs for one same-style V3 page forward pass."""

    reconstructed: torch.Tensor
    raw_content: torch.Tensor
    content_vq: torch.Tensor
    target_indices: torch.Tensor
    commitment: torch.Tensor
    style: torch.Tensor
    losses: dict[str, torch.Tensor]


def forward_v3_page(
    v3,
    images: torch.Tensor,
    v3_loss_fn,
    *,
    freeze_codebook: bool,
) -> V3PageForward:
    """Run `[B,26,C,H,W] -> V3 -> full native V3 loss`."""
    loss_kwargs = {}
    if getattr(v3_loss_fn, "rank_enabled", False):
        *outputs, native_vq = v3.model(
            images, freeze_codebook=freeze_codebook, return_native=True
        )
        loss_kwargs["native_vq"] = native_vq
    else:
        outputs = v3.model(images, freeze_codebook=freeze_codebook)
    reconstructed, raw_content, content_vq, indices, commitment, style = outputs
    losses = v3_loss_fn.compute_loss(
        reconstructed,
        raw_content,
        content_vq,
        commitment,
        style,
        images,
        **loss_kwargs,
    )
    return V3PageForward(
        reconstructed=reconstructed,
        raw_content=raw_content,
        content_vq=content_vq,
        target_indices=indices,
        commitment=commitment,
        style=style,
        losses=losses,
    )


def encode_with_vq_ste(
    v3,
    images: torch.Tensor,
    *,
    freeze_codebook: bool,
    ema_update_weight: float | None = None,
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]:
    """Encode images with hard VQ values and an explicit encoder-side STE."""
    raw_content, style = v3.encode_triplet(images)
    hard_vq, indices, _ = v3.quantize_content(
        raw_content.detach(),
        freeze_codebook=freeze_codebook,
        ema_update_weight=ema_update_weight,
    )
    if hard_vq.shape != raw_content.shape:
        raise ValueError(
            "Decoder-space VQ codes must match the content embedding shape."
        )
    content_vq = raw_content + (hard_vq - raw_content).detach()
    return raw_content, style, content_vq, indices


def sample_page_addition_positions(
    *,
    content_labels: torch.Tensor,
    triplets: torch.Tensor,
    triplets_per_page: int,
    generator: torch.Generator | None = None,
) -> tuple[torch.Tensor, torch.Tensor]:
    """Sample arithmetic triples and locate each label within its source page."""
    batch_size = int(content_labels.size(0))
    sample_count = max(int(triplets_per_page), 1)
    sampled = torch.randint(
        low=0,
        high=int(triplets.size(0)),
        size=(batch_size, sample_count),
        device=content_labels.device,
        generator=generator,
    )
    sampled_triplets = triplets[sampled]
    matches = content_labels[:, None, None, :] == sampled_triplets[:, :, :, None]
    if not bool(matches.any(dim=-1).all().item()):
        raise ValueError("A V3 page is missing a requested addition label.")
    return sampled_triplets, matches.float().argmax(dim=-1)


def gather_page_triplet_values(
    page_values: torch.Tensor, positions: torch.Tensor
) -> torch.Tensor:
    """Gather `[a,b,c]` tensors from each page at sampled positions."""
    page_idx = torch.arange(page_values.size(0), device=page_values.device)[:, None, None]
    return page_values[page_idx, positions]


def sample_page_addition_batch(
    *,
    content_vq: torch.Tensor,
    target_indices: torch.Tensor,
    content_labels: torch.Tensor,
    triplets: torch.Tensor,
    triplets_per_page: int,
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    """Create a flat same-page addition batch from one V3 page batch."""
    sampled_triplets, positions = sample_page_addition_positions(
        content_labels=content_labels,
        triplets=triplets,
        triplets_per_page=triplets_per_page,
    )
    gathered_content = gather_page_triplet_values(content_vq, positions).reshape(
        -1, 3, content_vq.size(-1)
    )
    gathered_indices = gather_page_triplet_values(target_indices, positions).reshape(
        -1, 3
    )
    return gathered_content, gathered_indices, sampled_triplets.reshape(-1, 3)
