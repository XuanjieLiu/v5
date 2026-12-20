"""V3-only OOD continuation on pages or same/mixed-style arithmetic triplets."""
from copy import deepcopy

import torch
from torch.utils.data import DataLoader

from ..data import RandomStyleV3TripletDataset, enumerate_int_triplets
from .common import forward_v3_page, gather_page_triplet_values, sample_page_addition_positions


def original_finetune_v3_config(source_config, decoder_style_mode, structure_weight=1.0,
                                *, recon_weight=1.0):
    if decoder_style_mode not in {"fragment", "page_mean"}:
        raise ValueError("decoder_style_mode must be fragment or page_mean")
    config = deepcopy(source_config)
    # RD supervision belongs to source pretraining, never reconstruction-only FT.
    config.pop("representation_distillation", None)
    config["model_config"]["decoder_style_mode"] = decoder_style_mode
    # The pretrained substrate uses rank regularization; the original V3
    # adaptation objective does not. Keep unpooled style for structure losses.
    config["loss_config"] = {
        "relativity": 15,
        "weights": {
            "recon_loss": float(recon_weight),
            "content_loss": float(structure_weight),
            "style_loss": float(structure_weight),
            "sample_loss": float(structure_weight),
            "fragment_loss": float(structure_weight),
            "commit_loss": 0.1,
        },
    }
    return config


def select_finetune_batch(batch, config, generator):
    """Select image fragments BEFORE encoding; labels only choose the dataset."""
    if config.get("finetune_input_mode", "page") in {"page", "iid_image"}:
        return batch
    if config["finetune_input_mode"] == "random_style_triplet":
        if batch["images"].shape[1] != 3:
            raise ValueError("Random-style triplets must be cropped by the dataset before encoding")
        return batch
    if config["finetune_input_mode"] != "same_style_triplet":
        raise ValueError("Unknown V3-only input mode")
    labels = batch["content_labels"]
    table = torch.tensor(enumerate_int_triplets(0, len(config["content_symbols"]) - 1),
                         dtype=torch.long, device=labels.device)
    numbers, positions = sample_page_addition_positions(
        content_labels=labels, triplets=table, triplets_per_page=1, generator=generator)
    selected = dict(batch)
    for key in ("images", "content_labels", "style_labels"):
        selected[key] = gather_page_triplet_values(batch[key], positions)[:, 0]
    if not torch.equal(selected["content_labels"], numbers[:, 0]):
        raise RuntimeError("Triplet fragment positions do not match sampled labels")
    if not bool((selected["style_labels"] == selected["style_labels"][:, :1]).all()):
        raise RuntimeError("V3-only triplets must share a single page style")
    selected["sampled_numbers"] = numbers[:, 0]
    selected["fragment_positions"] = positions[:, 0]
    return selected


def make_random_style_finetune_loader(config, letter_dir, *, training):
    dataset = RandomStyleV3TripletDataset(
        letter_dir, content_symbols=config["content_symbols"],
        fragment_len=int(config["fragment_len"]), deterministic=not training,
        sample_seed=int(config["seed"] if training else config["finetune_triplet_eval_seed"]),
        max_pages=0 if training else int(config["val_max_pages"]),
        pages_per_style=int(config.get("finetune_train_pages_per_style", 0)) if training else 0,
        subset_seed=int(config.get("finetune_subset_seed", 0)))
    workers = int(config["num_workers"]) if training else 0
    kwargs = dict(batch_size=int(config["batch_size"] if training else config["eval_page_batch_size"]),
                  shuffle=training, num_workers=workers, persistent_workers=workers > 0,
                  pin_memory=bool(config["pin_memory"]),
                  drop_last=training and bool(config["finetune_drop_last"]),
                  generator=torch.Generator().manual_seed(int(config["seed"])))
    if workers > 0:
        kwargs["prefetch_factor"] = int(config["dataloader_prefetch_factor"])
    return DataLoader(dataset, **kwargs)


def iter_finetune_eval_batches(loader, config):
    """A reset private RNG makes the validation triples identical at every step."""
    generator = torch.Generator().manual_seed(int(config.get("finetune_triplet_eval_seed", 7701)))
    for batch in loader:
        yield select_finetune_batch(batch, config, generator)


def configure_finetune_parameters(v3):
    v3.set_trainable(True)
    # EMA atoms update in forward, never by AdamW; keep VQ projections fixed too.
    v3.model.vq.requires_grad_(False)
    return [p for p in v3.model.parameters() if p.requires_grad]


def forward_finetune_page(v3, loss_fn, batch, *, update_bn_stats=True, update_codebook=False):
    """Encode the selected page/triplet; no metadata or arithmetic enters loss."""
    v3.model.train()
    if not update_bn_stats:
        # Keep BN affine parameters trainable, but use the source running statistics.
        for module in v3.model.modules():
            if isinstance(module, torch.nn.modules.batchnorm._BatchNorm):
                module.eval()
    images = batch["images"].to(v3.device, non_blocking=True)
    return forward_v3_page(v3, images, loss_fn, freeze_codebook=not update_codebook)
