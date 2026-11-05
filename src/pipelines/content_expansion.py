"""New-content V3 continuation: independent same-style page domains, no arithmetic."""
from pathlib import Path

import torch
import torch.nn.functional as F
from torch.utils.data import DataLoader, Subset

from ..data import V3PageDataset
from ..train import resolve_path
from ..v3_wrapper import FrozenV3, dump_yaml, load_yaml
from .common import V3PageForward, forward_v3_page
from .v3_finetuning import original_finetune_v3_config, configure_finetune_parameters


OLD_SYMBOLS = "0123456789abcdef"
NEW_SYMBOLS = "ABCDEF"
SYMBOLS = OLD_SYMBOLS + NEW_SYMBOLS
LOSS_KEYS = ("recon_loss", "commit_loss", "content_loss", "style_loss",
             "sample_loss", "fragment_loss", "v3_loss", "total_loss")


def page_loader(config, domain, split, *, train=False, pages_per_style=0):
    symbols = OLD_SYMBOLS if domain == "old" else NEW_SYMBOLS
    root = resolve_path(config[f"{domain}_data_root"])
    dataset = V3PageDataset(root / split, n_fragments=len(symbols),
                            content_symbols=symbols, deterministic=True)
    if pages_per_style:
        counts, indices = {}, []
        for i, record in enumerate(dataset.page_index.records):
            if counts.get(record.style, 0) < pages_per_style:
                indices.append(i)
                counts[record.style] = counts.get(record.style, 0) + 1
        if len(counts) != 8 or set(counts.values()) != {pages_per_style}:
            raise ValueError("Insufficient balanced style pages")
        dataset = Subset(dataset, indices)
    workers = int(config["num_workers"]) if train else 0
    kwargs = dict(batch_size=int(config[f"{domain}_batch_size"] if train else config["eval_batch_size"]),
                  shuffle=train, drop_last=train, num_workers=workers,
                  persistent_workers=workers > 0, pin_memory=True,
                  generator=torch.Generator().manual_seed(config["seed"] + (domain == "old")))
    if workers:
        kwargs["prefetch_factor"] = 2
    return DataLoader(dataset, **kwargs)


def expanded_state(source, template, centers):
    """Preserve every original tensor/prefix; initialize only appended EMA rows."""
    state = {k: v.clone() for k, v in template.items()}
    old_k = source["vq._codebook.embed"].shape[1]
    new_k = state["vq._codebook.embed"].shape[1]
    if centers.shape != (new_k - old_k, state["vq._codebook.embed"].shape[-1]) or new_k <= old_k:
        raise ValueError("Centroid shape must match the appended code slots")
    if set(source) != set(state):
        raise ValueError("Unexpected source/expanded model keys")
    for key, value in source.items():
        if value.shape == state[key].shape:
            state[key] = value.clone()
        elif key in {"vq._codebook.embed", "vq._codebook.embed_avg"}:
            assert value.shape[1] == old_k and state[key].shape[1] == new_k
            state[key][:, :old_k] = value
        elif key == "vq._codebook.cluster_size":
            assert value.shape == (1, old_k) and state[key].shape == (1, new_k)
            state[key][:, :old_k] = value
        else:
            raise ValueError(f"Unsupported expanded parameter: {key}")
    pseudo_count = source["vq._codebook.cluster_size"].mean().clamp_min(16)
    state["vq._codebook.embed"][:, old_k:] = centers
    state["vq._codebook.embed_avg"][:, old_k:] = centers * pseudo_count
    state["vq._codebook.cluster_size"][:, old_k:] = pseudo_count
    assert bool(state["vq._codebook.initted"].all())
    return state


def effective_config(config):
    source = load_yaml(resolve_path(config["v3_config"]))
    effective = original_finetune_v3_config(source, "fragment", config["finetune_structure_loss_weight"])
    effective["model_config"]["n_atoms"] = int(config.get("content_codebook_size", 22))
    return effective


def build_model(config, run_dir, device):
    from ..adapt import sha256_file
    effective = effective_config(config)
    path = Path(run_dir) / "v3_effective_config.yaml"
    dump_yaml(effective, path)
    # Shape expansion is performed explicitly in preparation, never via strict=False.
    v3 = FrozenV3(resolve_path(config["v3_root"]), path, None, device,
                  trainable=True, freeze_codebook=True)
    state = torch.load(resolve_path(config["expanded_checkpoint"]), map_location="cpu", weights_only=False)
    if state["symbols"] != SYMBOLS or state["source_checkpoint"] != str(resolve_path(config["v3_checkpoint"])):
        raise ValueError("Mismatched expanded substrate")
    if state["source_sha256"] != sha256_file(resolve_path(config["v3_checkpoint"])):
        raise ValueError("Source checkpoint changed since expansion")
    if state["new_dataset_manifest_sha256"] != sha256_file(resolve_path(config["new_data_root"]) / "manifest.json"):
        raise ValueError("New-content data changed since expansion")
    if state["model"]["vq._codebook.embed"].shape[1] != effective["model_config"]["n_atoms"]:
        raise ValueError("Expanded checkpoint codebook size differs from config")
    v3.model.load_state_dict(state["model"], strict=True)
    params = configure_finetune_parameters(v3)
    return v3, params


def forward_mixed_domains(v3, loss_fn, new_images, old_images):
    """One image forward/BN update; restore page axes before native V3 losses."""
    model = v3.model
    if model.active_decoder_style_mode != "fragment":
        raise ValueError("Mixed-image forward requires fragment-style decoding")
    if (getattr(model, "quantizer_backend", "ema") != "ema"
            or not isinstance(model.vq.project_in, torch.nn.Identity)
            or not isinstance(model.vq.project_out, torch.nn.Identity)):
        raise ValueError("Mixed commitment requires native, unprojected EMA VQ")
    if getattr(loss_fn, "rank_enabled", False):
        raise ValueError("Content expansion excludes rank regularization")
    pages = [x.to(v3.device) for x in (new_images, old_images)]
    flat = torch.cat([x.flatten(0, 1) for x in pages]).unsqueeze(0)
    recon, raw, quantized, indices, _, style = model(flat, freeze_codebook=True)
    outputs, offset = [], 0
    for images in pages:
        batch, fragments = images.shape[:2]
        count = batch * fragments
        values = [x[:, offset:offset + count].reshape(batch, fragments, *x.shape[2:])
                  for x in (recon, raw, quantized, indices, style)]
        reconstructed, content, vq_content, codes, emb_s = values
        # Native VQ uses mean MSE(raw, stopgrad(atom)), commitment_weight=1.
        # Recompute each domain's mean, not the pooled scalar, to retain Lnew+Lold.
        commitment = F.mse_loss(content, vq_content.detach())
        losses = loss_fn.compute_loss(reconstructed, content, vq_content,
                                      commitment, emb_s, images)
        outputs.append(V3PageForward(reconstructed, content, vq_content, codes,
                                     commitment, emb_s, losses))
        offset += count
    return outputs


def forward_domains(v3, loss_fn, new_images, old_images=None, replay_weight=1.0,
                    *, forward_mode="separate"):
    """Each V3 loss sees intact single-style pages; metadata never enters loss.

    Hold the codebook fixed during both forwards and the single summed backward.
    A separate image EMA call updates it once from the combined observed latents.
    """
    v3.model.train()
    if forward_mode not in {"separate", "mixed"}:
        raise ValueError("Unknown content_forward_mode")
    if forward_mode == "mixed" and old_images is not None:
        new, old = forward_mixed_domains(v3, loss_fn, new_images, old_images)
    else:
        new = forward_v3_page(v3, new_images.to(v3.device), loss_fn, freeze_codebook=True)
        old = None if old_images is None else forward_v3_page(
            v3, old_images.to(v3.device), loss_fn, freeze_codebook=True)
    total = new.losses["total_loss"]
    if old is not None:
        total = total + float(replay_weight) * old.losses["total_loss"]
    return total, new, old


@torch.no_grad()
def update_image_ema(v3, new, old=None, *, record_replacements=False):
    raw = [new.raw_content.detach().reshape(-1, v3.content_dim)]
    if old is not None:
        raw.append(old.raw_content.detach().reshape(-1, v3.content_dim))
    v3.model.vq.train()
    if not record_replacements:
        v3.model.quantize(torch.cat(raw).unsqueeze(0), freeze_codebook=False)
        return []
    # Observe the actual native replacement mask; do not infer resets from drift.
    cb = v3.model.vq._codebook
    previous = cb.__dict__.get("replace")
    replace = cb.replace
    replaced = []
    def record(batch_samples, batch_mask):
        replaced.extend(batch_mask[0].nonzero().flatten().cpu().tolist())
        return replace(batch_samples, batch_mask)
    cb.replace = record
    try:
        v3.model.quantize(torch.cat(raw).unsqueeze(0), freeze_codebook=False)
    finally:
        if previous is None:
            del cb.replace
        else:
            cb.replace = previous
    return replaced
