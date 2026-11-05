from __future__ import annotations

import json
import random
import string
from collections import Counter
from glob import glob
from dataclasses import dataclass
from pathlib import Path
from typing import Dict, Iterable, List, Sequence, Tuple

import numpy as np
import torch
from PIL import Image
from torch.utils.data import DataLoader, Dataset


Triplet = Tuple[int, int, int]

DEFAULT_CONTENT_SYMBOLS = string.ascii_uppercase

STYLE_NAMES = [
    "black",
    "blue",
    "green",
    "red",
    "teal",
    "purple",
    "orange",
    "brown",
]


def ordered_style_names(styles: Iterable[str]) -> List[str]:
    observed = set(styles)
    extras = sorted(observed.difference(STYLE_NAMES))
    return list(STYLE_NAMES) + extras


def normalize_content_symbols(content_symbols: str | Sequence[str] | None) -> str:
    if content_symbols is None:
        return DEFAULT_CONTENT_SYMBOLS
    if isinstance(content_symbols, str):
        symbols = content_symbols
    else:
        symbols = "".join(str(symbol) for symbol in content_symbols)
    if not symbols:
        raise ValueError("content_symbols must not be empty.")
    if len(set(symbols)) != len(symbols):
        raise ValueError("content_symbols must contain unique one-character symbols.")
    if any(len(symbol) != 1 for symbol in symbols):
        raise ValueError("Every content symbol must be exactly one character.")
    return symbols


def make_number_letter_map(
    number_min: int = 0,
    number_max: int = 20,
    content_symbols: str | Sequence[str] | None = None,
) -> Dict[int, str]:
    if number_min != 0:
        raise ValueError("V5 symbol mappings currently assume number_min == 0.")
    symbols = normalize_content_symbols(content_symbols)
    if number_max >= len(symbols):
        raise ValueError(
            f"number_max={number_max} needs at least {number_max + 1} symbols; "
            f"content_symbols has {len(symbols)}."
        )
    return {number: symbols[number] for number in range(number_min, number_max + 1)}


def enumerate_int_triplets(number_min: int = 0, number_max: int = 20) -> List[Triplet]:
    if number_min != 0:
        raise ValueError("Addition triplets currently assume number_min == 0.")
    triplets: List[Triplet] = []
    for a in range(number_min, number_max + 1):
        for b in range(number_min, number_max + 1):
            c = a + b
            if c <= number_max:
                triplets.append((a, b, c))
    return triplets


def split_triplets(
    triplets: Sequence[Triplet],
    train_ratio: float,
    seed: int,
) -> Tuple[List[Triplet], List[Triplet]]:
    if not 0 < train_ratio < 1:
        raise ValueError("train_ratio must be between 0 and 1.")
    shuffled = list(triplets)
    rng = random.Random(seed)
    rng.shuffle(shuffled)
    train_size = int(len(shuffled) * train_ratio)
    train_triplets = sorted(shuffled[:train_size])
    eval_triplets = sorted(shuffled[train_size:])
    return train_triplets, eval_triplets


def save_split(path: Path, train_triplets: Sequence[Triplet], eval_triplets: Sequence[Triplet]) -> None:
    payload = {
        "train": [list(t) for t in train_triplets],
        "eval": [list(t) for t in eval_triplets],
        "train_count": len(train_triplets),
        "eval_count": len(eval_triplets),
    }
    path.write_text(json.dumps(payload, indent=2), encoding="utf-8")


def _parse_page_path(path: Path, content_symbols: str) -> Tuple[str, str]:
    stem = path.stem
    if "_" not in stem:
        raise ValueError(f"Symbol page name must be '<symbols>_<style>.png': {path}")
    symbols, style = stem.rsplit("_", 1)
    if len(symbols) != len(content_symbols) or set(symbols) != set(content_symbols):
        raise ValueError(
            f"Expected one permutation of {content_symbols!r} in page name, "
            f"got {symbols!r} for {path}."
        )
    return symbols, style


def _pil_to_v3_tensor(img: Image.Image) -> torch.Tensor:
    arr = np.asarray(img.convert("RGB"), dtype=np.float32) / 255.0
    tensor = torch.from_numpy(arr).permute(2, 0, 1)
    return tensor * 2.0 - 1.0


@dataclass(frozen=True)
class PageRecord:
    path: Path
    letters: str
    style: str


class UppercasePageIndex:
    def __init__(
        self,
        letter_dir: str | Path,
        fragment_len: int = 32,
        record_order: str = "sorted",
        content_symbols: str | Sequence[str] | None = None,
    ):
        self.letter_dir = Path(letter_dir)
        self.fragment_len = fragment_len
        self.record_order = str(record_order)
        self.content_symbols = normalize_content_symbols(content_symbols)
        self.symbol_to_idx = {
            symbol: idx for idx, symbol in enumerate(self.content_symbols)
        }
        if self.record_order not in {"sorted", "filesystem"}:
            raise ValueError("record_order must be 'sorted' or 'filesystem'.")
        self.records = self._load_records()
        if not self.records:
            raise FileNotFoundError(f"No symbol page PNG files found in {self.letter_dir}")
        self.style_names = ordered_style_names(record.style for record in self.records)
        self.style_to_idx = {style: idx for idx, style in enumerate(self.style_names)}

    def _load_records(self) -> List[PageRecord]:
        if self.record_order == "filesystem":
            # Match VVI's historical glob-based LettersDataset exactly.
            paths = [Path(path) for path in glob(str(self.letter_dir / "*.png"))]
        else:
            paths = sorted(self.letter_dir.glob("*.png"))
        records: List[PageRecord] = []
        for path in paths:
            letters, style = _parse_page_path(path, self.content_symbols)
            records.append(PageRecord(path=path, letters=letters, style=style))
        return records

    def __len__(self) -> int:
        return len(self.records)

    def sample_fragment(self, letter: str, rng: random.Random) -> Tuple[torch.Tensor, str, Path]:
        record = self.records[rng.randrange(len(self.records))]
        return self.fragment_from_record(letter, record)

    def fragment_from_record(
        self, letter: str, record: PageRecord
    ) -> Tuple[torch.Tensor, str, Path]:
        try:
            letter_idx = record.letters.index(letter)
        except ValueError as exc:
            raise ValueError(f"Letter {letter} is missing from {record.path}") from exc
        x0 = letter_idx * self.fragment_len
        with Image.open(record.path) as img:
            fragment = img.crop((x0, 0, x0 + self.fragment_len, img.height))
            tensor = _pil_to_v3_tensor(fragment)
        return tensor, record.style, record.path

    def load_all_fragments(self, max_pages: int | None = None) -> Tuple[torch.Tensor, torch.Tensor]:
        records = self.records[:max_pages] if max_pages is not None else self.records
        all_fragments: List[torch.Tensor] = []
        all_labels: List[int] = []
        for record in records:
            with Image.open(record.path) as img:
                for pos, letter in enumerate(record.letters):
                    x0 = pos * self.fragment_len
                    fragment = img.crop((x0, 0, x0 + self.fragment_len, img.height))
                    all_fragments.append(_pil_to_v3_tensor(fragment))
                    all_labels.append(self.symbol_to_idx[letter])
        return torch.stack(all_fragments, dim=0), torch.tensor(all_labels, dtype=torch.long)

    def load_all_fragments_with_metadata(
        self,
        max_pages: int | None = None,
    ) -> Tuple[torch.Tensor, torch.Tensor, torch.Tensor, Dict[str, object]]:
        records = self.records[:max_pages] if max_pages is not None else self.records
        style_to_idx = self.style_to_idx
        all_fragments: List[torch.Tensor] = []
        all_labels: List[int] = []
        all_styles: List[int] = []
        all_paths: List[str] = []
        for record in records:
            with Image.open(record.path) as img:
                for pos, letter in enumerate(record.letters):
                    x0 = pos * self.fragment_len
                    fragment = img.crop((x0, 0, x0 + self.fragment_len, img.height))
                    all_fragments.append(_pil_to_v3_tensor(fragment))
                    all_labels.append(self.symbol_to_idx[letter])
                    all_styles.append(style_to_idx[record.style])
                    all_paths.append(str(record.path))
        metadata = {
            "style_to_idx": style_to_idx,
            "idx_to_style": {str(idx): style for style, idx in style_to_idx.items()},
            "page_count": len(records),
            "fragment_count": len(all_fragments),
            "page_paths": sorted({path for path in all_paths}),
        }
        return (
            torch.stack(all_fragments, dim=0),
            torch.tensor(all_labels, dtype=torch.long),
            torch.tensor(all_styles, dtype=torch.long),
            metadata,
        )


class AdditionTripletDataset(Dataset):
    def __init__(
        self,
        triplets: Sequence[Triplet],
        letter_dir: str | Path,
        number_to_letter: Dict[int, str],
        fragment_len: int = 32,
        deterministic: bool = False,
        sample_seed: int = 0,
        samples_per_triplet: int = 1,
        content_symbols: str | Sequence[str] | None = None,
    ):
        self.triplets = list(triplets)
        self.page_index = UppercasePageIndex(
            letter_dir,
            fragment_len=fragment_len,
            content_symbols=content_symbols,
        )
        self.number_to_letter = dict(number_to_letter)
        self.deterministic = deterministic
        self.sample_seed = sample_seed
        self.samples_per_triplet = int(samples_per_triplet)
        if self.samples_per_triplet <= 0:
            raise ValueError("samples_per_triplet must be positive.")
        self.records_by_style = {
            style: [
                record for record in self.page_index.records if record.style == style
            ]
            for style in self.page_index.style_names
        }
        if self.deterministic and self.samples_per_triplet > 1:
            rounds = (
                self.samples_per_triplet + len(self.page_index.style_names) - 1
            ) // len(self.page_index.style_names)
            if any(len(records) < rounds for records in self.records_by_style.values()):
                raise ValueError(
                    "Not enough pages per style for distinct deterministic "
                    "samples_per_triplet."
                )

    def __len__(self) -> int:
        return len(self.triplets) * self.samples_per_triplet

    def _rng_for_index(self, idx: int) -> random.Random:
        if self.deterministic:
            return random.Random(self.sample_seed + idx * 1009)
        return random

    def __getitem__(self, idx: int):
        triplet_idx, sample_idx = divmod(idx, self.samples_per_triplet)
        triplet = self.triplets[triplet_idx]
        rng = self._rng_for_index(idx)
        fragments: List[torch.Tensor] = []
        sampled_style_names: List[str] = []
        page_paths: List[str] = []
        for operand_idx, number in enumerate(triplet):
            letter = self.number_to_letter[int(number)]
            if self.deterministic and self.samples_per_triplet > 1:
                selector = random.Random(
                    self.sample_seed + triplet_idx * 1009 + operand_idx * 104729
                )
                available_styles = self.page_index.style_names
                style_offset = selector.randrange(len(available_styles))
                style = available_styles[
                    (style_offset + sample_idx) % len(available_styles)
                ]
                style_round = sample_idx // len(available_styles)
                records = self.records_by_style[style]
                page_offset = selector.randrange(len(records))
                record = records[(page_offset + style_round) % len(records)]
                fragment, style, path = self.page_index.fragment_from_record(
                    letter, record
                )
            else:
                fragment, style, path = self.page_index.sample_fragment(letter, rng)
            fragments.append(fragment)
            sampled_style_names.append(style)
            page_paths.append(str(path))
        images = torch.stack(fragments, dim=0)
        numbers = torch.tensor(triplet, dtype=torch.long)
        item = {
            "images": images,
            "numbers": numbers,
            "styles": sampled_style_names,
            "page_paths": page_paths,
            "triplet_index": triplet_idx,
            "sample_index": sample_idx,
        }
        return item


class RandomStyleV3TripletDataset(Dataset):
    """V3-only inputs: uniform arithmetic triples, independently sampled pages.

    Length counts draws, not unique pages: a smaller training pool keeps the
    original traversal length. Labels select crops, never loss targets.
    Validation uses the same capped page pool as the page-based health loader.
    """

    def __init__(self, letter_dir, *, content_symbols, fragment_len=32,
                 deterministic=False, sample_seed=0, max_pages=0,
                 pages_per_style=0, subset_seed=0):
        self.page_index = UppercasePageIndex(
            letter_dir, fragment_len=fragment_len, content_symbols=content_symbols)
        self.records = self.page_index.records
        if max_pages > 0:
            self.records = self.records[:int(max_pages)]
        self.draw_count = len(self.records)
        if not isinstance(pages_per_style, int) or isinstance(pages_per_style, bool) or pages_per_style < 0:
            raise ValueError("pages_per_style must be a nonnegative integer")
        self.pages_per_style = pages_per_style
        self.subset_seed = int(subset_seed)
        if pages_per_style:
            groups = {}
            for record in self.records:
                groups.setdefault(record.style, []).append(record)
            rng = random.Random(self.subset_seed)
            selected = []
            for style, records in sorted(groups.items()):
                if len(records) < pages_per_style:
                    raise ValueError(f"Style {style} has {len(records)} pages, requested {pages_per_style}")
                # Shuffle the whole group so smaller budgets are nested subsets.
                rng.shuffle(records)
                selected.extend(records[:pages_per_style])
            self.records = sorted(selected, key=lambda record: record.path)
        self.triplets = enumerate_int_triplets(0, len(self.page_index.content_symbols) - 1)
        self.deterministic = deterministic
        self.sample_seed = int(sample_seed)

    def __len__(self):
        return self.draw_count

    def sampling_manifest(self):
        return {
            "data_dir": str(self.page_index.letter_dir.resolve()),
            "content_symbols": self.page_index.content_symbols,
            "pages_per_style_limit": self.pages_per_style,
            "subset_seed": self.subset_seed,
            "available_page_count": self.draw_count,
            "selected_page_count": len(self.records),
            "selected_fragment_count": len(self.records) * len(self.page_index.content_symbols),
            "triplet_draws_per_traversal": len(self),
            "style_page_counts": dict(sorted(Counter(r.style for r in self.records).items())),
            "color_character_counts": {
                style: {symbol: sum(symbol in r.letters for r in self.records if r.style == style)
                        for symbol in self.page_index.content_symbols}
                for style in sorted({r.style for r in self.records})
            },
            "pages": [{"path": str(r.path.resolve()), "style": r.style, "symbols": r.letters}
                      for r in self.records],
        }

    def __getitem__(self, idx):
        rng = random.Random(self.sample_seed + idx * 1009) if self.deterministic else random
        numbers = self.triplets[rng.randrange(len(self.triplets))]
        images, styles, paths, positions = [], [], [], []
        for number in numbers:
            record = self.records[rng.randrange(len(self.records))]
            symbol = self.page_index.content_symbols[number]
            image, style, path = self.page_index.fragment_from_record(symbol, record)
            images.append(image)
            styles.append(self.page_index.style_to_idx[style])
            paths.append(str(path))
            positions.append(record.letters.index(symbol))
        return {"images": torch.stack(images), "content_labels": torch.tensor(numbers),
                "sampled_numbers": torch.tensor(numbers), "style_labels": torch.tensor(styles),
                "page_paths": paths, "fragment_positions": torch.tensor(positions)}


class CanonicalAdditionTableDataset(Dataset):
    """Label-only arithmetic table used by supervised AOST oracle teachers."""

    def __init__(self, triplets: Sequence[Triplet]):
        self.triplets = list(triplets)

    def __len__(self) -> int:
        return len(self.triplets)

    def __getitem__(self, idx: int):
        return {"numbers": torch.tensor(self.triplets[idx], dtype=torch.long)}


class V3PageDataset(Dataset):
    def __init__(
        self,
        letter_dir: str | Path,
        fragment_len: int = 32,
        n_fragments: int = 26,
        deterministic: bool = False,
        sample_seed: int = 0,
        record_order: str = "sorted",
        content_symbols: str | Sequence[str] | None = None,
    ):
        self.content_symbols = normalize_content_symbols(content_symbols)
        if not 1 <= int(n_fragments) <= len(self.content_symbols):
            raise ValueError(
                f"n_fragments must be in [1, {len(self.content_symbols)}] for "
                "the configured symbol page samples."
            )
        self.page_index = UppercasePageIndex(
            letter_dir,
            fragment_len=fragment_len,
            record_order=record_order,
            content_symbols=self.content_symbols,
        )
        self.fragment_len = int(fragment_len)
        self.n_fragments = int(n_fragments)
        self.deterministic = bool(deterministic)
        self.sample_seed = int(sample_seed)
        self.letter_to_idx = {
            symbol: idx for idx, symbol in enumerate(self.content_symbols)
        }
        self.style_to_idx = self.page_index.style_to_idx

    def __len__(self) -> int:
        return len(self.page_index)

    def _start_for_index(self, idx: int) -> int:
        max_start = len(self.content_symbols) - self.n_fragments
        if max_start <= 0:
            return 0
        if self.deterministic:
            rng = random.Random(self.sample_seed + idx * 1009)
            return rng.randrange(max_start + 1)
        return random.randrange(max_start + 1)

    def __getitem__(self, idx: int):
        record = self.page_index.records[idx]
        start = self._start_for_index(idx)
        stop = start + self.n_fragments
        fragments: List[torch.Tensor] = []
        with Image.open(record.path) as img:
            for pos in range(start, stop):
                x0 = pos * self.fragment_len
                fragment = img.crop((x0, 0, x0 + self.fragment_len, img.height))
                fragments.append(_pil_to_v3_tensor(fragment))
        content_labels = torch.tensor([self.letter_to_idx[letter] for letter in record.letters[start:stop]], dtype=torch.long)
        style_idx = self.style_to_idx.get(record.style)
        if style_idx is None:
            raise ValueError(f"Unknown uppercase style {record.style!r} in {record.path}")
        style_labels = torch.full((self.n_fragments,), int(style_idx), dtype=torch.long)
        return {
            "images": torch.stack(fragments, dim=0),
            "content_labels": content_labels,
            "style_labels": style_labels,
            "style_name": record.style,
            "page_path": str(record.path),
        }


def make_triplet_loader(
    triplets: Sequence[Triplet],
    letter_dir: str | Path,
    number_to_letter: Dict[int, str],
    batch_size: int,
    fragment_len: int = 32,
    deterministic: bool = False,
    sample_seed: int = 0,
    shuffle: bool = False,
    num_workers: int = 0,
    pin_memory: bool = False,
    prefetch_factor: int | None = None,
    generator: torch.Generator | None = None,
    persistent_workers: bool | None = None,
    samples_per_triplet: int = 1,
    content_symbols: str | Sequence[str] | None = None,
    drop_last: bool = False,
) -> DataLoader:
    dataset = AdditionTripletDataset(
        triplets=triplets,
        letter_dir=letter_dir,
        number_to_letter=number_to_letter,
        fragment_len=fragment_len,
        deterministic=deterministic,
        sample_seed=sample_seed,
        samples_per_triplet=samples_per_triplet,
        content_symbols=content_symbols,
    )
    if drop_last and len(dataset) < batch_size:
        raise ValueError(
            "drop_last=True would produce no triplet batches: "
            f"{len(dataset)} samples < batch_size={batch_size}."
        )
    loader_kwargs = {
        "batch_size": batch_size,
        "shuffle": shuffle,
        "drop_last": drop_last,
        "num_workers": num_workers,
        "persistent_workers": (
            num_workers > 0
            if persistent_workers is None
            else bool(persistent_workers) and num_workers > 0
        ),
        "pin_memory": pin_memory,
        "generator": generator,
    }
    if num_workers > 0 and prefetch_factor is not None:
        loader_kwargs["prefetch_factor"] = int(prefetch_factor)
    return DataLoader(dataset, **loader_kwargs)


def make_canonical_table_loader(
    triplets: Sequence[Triplet],
    batch_size: int,
    shuffle: bool = False,
    generator: torch.Generator | None = None,
) -> DataLoader:
    return DataLoader(
        CanonicalAdditionTableDataset(triplets),
        batch_size=batch_size,
        shuffle=shuffle,
        num_workers=0,
        generator=generator,
    )


def make_v3_page_loader(
    letter_dir: str | Path,
    batch_size: int,
    fragment_len: int = 32,
    n_fragments: int = 26,
    deterministic: bool = False,
    sample_seed: int = 0,
    shuffle: bool = False,
    num_workers: int = 0,
    pin_memory: bool = False,
    prefetch_factor: int | None = None,
    record_order: str = "sorted",
    generator: torch.Generator | None = None,
    persistent_workers: bool | None = None,
    content_symbols: str | Sequence[str] | None = None,
    drop_last: bool = False,
) -> DataLoader:
    dataset = V3PageDataset(
        letter_dir=letter_dir,
        fragment_len=fragment_len,
        n_fragments=n_fragments,
        deterministic=deterministic,
        sample_seed=sample_seed,
        record_order=record_order,
        content_symbols=content_symbols,
    )
    loader_kwargs = {
        "batch_size": batch_size,
        "drop_last": drop_last,
        "shuffle": shuffle,
        "num_workers": num_workers,
        "persistent_workers": (
            num_workers > 0
            if persistent_workers is None
            else bool(persistent_workers) and num_workers > 0
        ),
        "pin_memory": pin_memory,
        "generator": generator,
    }
    if num_workers > 0 and prefetch_factor is not None:
        loader_kwargs["prefetch_factor"] = int(prefetch_factor)
    return DataLoader(dataset, **loader_kwargs)


def iter_batches_forever(loader: DataLoader) -> Iterable[dict]:
    while True:
        for batch in loader:
            yield batch
