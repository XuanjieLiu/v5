"""Independent image draws for reconstruction-only V3 adaptation."""
from collections import Counter, defaultdict

import torch
from torch.utils.data import DataLoader, RandomSampler

from ..data import V3PageDataset


def cell_is_exposed(split, style_index, content_index):
    if split == "full":
        return True
    return (style_index + content_index) % 2 == {"checkerboard": 0, "complement": 1}[split]


class IIDImageDataset(V3PageDataset):
    """One eligible crop per training index. Evaluation reads eligible crops in page batches."""

    def __init__(self, config, letter_dir, *, training, max_pages=0, test=False):
        symbols = config["content_symbols"]
        super().__init__(letter_dir, fragment_len=int(config["fragment_len"]),
                         n_fragments=len(symbols), deterministic=True, content_symbols=symbols)
        self.training = training
        self.split = "full" if test else config["finetune_cell_split"]
        by_style = defaultdict(list)
        for i, record in enumerate(self.page_index.records):
            by_style[record.style].append(i)
        self.styles = sorted(by_style)
        if self.split != "full" and (len(symbols) % 2 or len(self.styles) % 2):
            raise ValueError("Checkerboard needs even numbers of symbols and styles")
        self.eligible = {
            style: [k for k in range(len(symbols)) if cell_is_exposed(self.split, j, k)]
            for j, style in enumerate(self.styles)
        }
        self.per_page = len(self.eligible[self.styles[0]])
        self.pages = list(range(len(self.page_index)))
        if 0 < max_pages < len(self.pages):
            # A lexicographic prefix can omit whole styles in small validation/smoke sets.
            if max_pages < len(self.styles):
                raise ValueError("Evaluation page cap must cover all OOD styles")
            self.pages = [i for row in zip(*(by_style[s] for s in self.styles)) for i in row][:max_pages]
            if len(self.pages) < max_pages:
                raise ValueError("Insufficient pages for a balanced evaluation subset")

    def __len__(self):
        return len(self.pages) * self.per_page if self.training else len(self.pages)

    def __getitem__(self, idx):
        if self.training:
            page, offset = divmod(idx, self.per_page)
            record = self.page_index.records[self.pages[page]]
            label = self.eligible[record.style][offset]
            image, _, _ = self.page_index.fragment_from_record(self.content_symbols[label], record)
            return {"images": image.unsqueeze(0)}
        batch = super().__getitem__(self.pages[idx])
        if self.split != "full":
            allowed = self.eligible[batch["style_name"]]
            mask = torch.tensor([label in allowed for label in batch["content_labels"].tolist()])
            for key in ("images", "content_labels", "style_labels"):
                batch[key] = batch[key][mask]
        return batch

    def sampling_manifest(self):
        pages = [self.page_index.records[i] for i in self.pages]
        return {
            "cell_split": self.split, "style_order": self.styles, "content_symbols": self.content_symbols,
            "eligible_content_indices": self.eligible,
            "sampling": "uniform_with_replacement" if self.training else "exhaustive",
            "selected_page_count": len(pages), "selected_fragment_count": len(pages) * self.per_page,
            "style_page_counts": dict(Counter(record.style for record in pages)),
            "pages": [{"path": str(record.path), "style": record.style} for record in pages],
        }


def make_iid_loader(config, letter_dir, *, training=False, test=False):
    if training and test:
        raise ValueError("Test crops cannot be used for training")
    cap = 0 if training else int(config["ood_test_max_pages" if test else "val_max_pages"])
    dataset = IIDImageDataset(config, letter_dir, training=training, test=test, max_pages=cap)
    if not training:
        return DataLoader(dataset, batch_size=int(config["eval_page_batch_size"]))
    workers = int(config["num_workers"])
    size = int(config["batch_size"])
    # Exactly max_steps full batches, independent of the eligible pool size or worker count.
    sampler = RandomSampler(dataset, replacement=True, num_samples=size * int(config["max_steps"]),
                            generator=torch.Generator().manual_seed(int(config["seed"])))
    return DataLoader(
        dataset, batch_size=size, sampler=sampler, num_workers=workers, persistent_workers=workers > 0,
        pin_memory=bool(config["pin_memory"]),
        prefetch_factor=int(config["dataloader_prefetch_factor"]) if workers else None,
    )


class IIDReconstructionLoss:
    """The V3 structure statistics divide by n*(n-1), undefined for singleton crops."""

    def compute_loss(self, reconstructed, raw_content, content_vq, commit_loss, style, images):
        recon = torch.nn.functional.mse_loss(reconstructed, images)
        return {"recon_loss": recon, "commit_loss": commit_loss,
                "total_loss": recon + 0.1 * commit_loss}


def fixed_cell_metrics(cells, styles, split):
    """Group fixed-source predictions by training eligibility and shared parity across arms."""
    groups = {key: {"correct": 0, "count": 0} for key in ("exposed", "heldout", "even", "odd")}
    for j, style in enumerate(styles):
        for k, counts in enumerate(cells[style]):
            exposure = "exposed" if cell_is_exposed(split, j, k) else "heldout"
            parity = "even" if (j + k) % 2 == 0 else "odd"
            for key in (exposure, parity):
                groups[key]["count"] += counts["count"]
                groups[key]["correct"] += counts["correct"]
    for row in groups.values():
        row["accuracy"] = row["correct"] / row["count"] if row["count"] else None
    return {"fixed_by_exposure": {k: groups[k] for k in ("exposed", "heldout")},
            "fixed_by_parity": {k: groups[k] for k in ("even", "odd")}}
