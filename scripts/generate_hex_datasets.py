from __future__ import annotations

import argparse
from collections import Counter
from concurrent.futures import ProcessPoolExecutor
import hashlib
import importlib.metadata
import json
import math
from pathlib import Path
import socket
import sys
import tempfile

import numpy as np
from PIL import Image


PROJECT_ROOT = Path(__file__).resolve().parents[1]
VVI_ROOT = (PROJECT_ROOT / "../variance-versus-invariance").resolve()
sys.path.insert(0, str(VVI_ROOT))

from dataloader.hex_digits_dataloader import C_LIST, S_LIST  # noqa: E402
from dataset.hex_digits.generate_v2 import sample_unique_ranks, unrank_hex  # noqa: E402
from dataset.phonenums.generate_v2 import sha256  # noqa: E402
from dataset.phonenums.number_office import NumberOffice  # noqa: E402


ALPHABET = "".join(C_LIST)
OOD_STYLES = ("pink", "salmon", "gold", "lime", "cyan", "magenta", "gray", "peru")
OOD_COUNTS = {"adapt": 256, "val": 64, "test": 256}
OOD_GENERATION_SEED = 20260923
OOD_SPLIT_SEED = 20260924


def arithmetic_triplets() -> list[list[int]]:
    return [
        [a, b, a + b]
        for a in range(len(C_LIST))
        for b in range(len(C_LIST))
        if a + b < len(C_LIST)
    ]


def _source_manifest(source_root: Path) -> tuple[Path, dict]:
    manifest_path = source_root / "manifest.json"
    manifest = json.loads(manifest_path.read_text(encoding="utf-8"))
    expected = {
        "dataset": "HexDigitsV2",
        "version": 2,
        "renderer_version": 2,
        "alphabet": ALPHABET,
        "label_values": {symbol: index for index, symbol in enumerate(C_LIST)},
        "styles": S_LIST,
        "page_size": [512, 48],
        "fragment_size": [32, 48],
    }
    for key, value in expected.items():
        if manifest.get(key) != value:
            raise ValueError(
                f"Unexpected source manifest field {key}: "
                f"{manifest.get(key)!r} != {value!r}"
            )
    return manifest_path, manifest


def generate_addition_view(source_root: Path, output_root: Path) -> Path:
    source_root = source_root.resolve()
    output_root = output_root.resolve()
    if output_root.exists():
        raise FileExistsError(f"Refusing to overwrite {output_root}")
    source_manifest_path, source = _source_manifest(source_root)
    triplets = arithmetic_triplets()
    if len(triplets) != 136:
        raise AssertionError(f"Expected 136 ordered no-carry pairs, got {len(triplets)}")

    staging = Path(
        tempfile.mkdtemp(prefix=f".{output_root.name}.building-", dir=output_root.parent)
    )
    payload = {
        "dataset": "HexAdditionV2",
        "version": 1,
        "storage": "manifest_backed_view",
        "operation": "ordered_single_hex_digit_addition_without_carry",
        "alphabet": ALPHABET,
        "label_values": {symbol: index for index, symbol in enumerate(C_LIST)},
        "number_min": 0,
        "number_max": 15,
        "ordered_triplet_count": len(triplets),
        "triplets": triplets,
        "train_triplets": triplets,
        "eval_triplets": triplets,
        "triplet_split_mode": "all",
        "source_dataset": source["dataset"],
        "source_dataset_version": source["version"],
        "source_renderer_version": source["renderer_version"],
        "source_manifest": str(source_manifest_path),
        "source_manifest_sha256": sha256(source_manifest_path),
        "source_splits": {
            "train": str((source_root / "train").resolve()),
            "val": str((source_root / "val").resolve()),
            "eval": str((source_root / "test").resolve()),
        },
        "seen_styles": S_LIST,
        "operand_sampling": (
            "a, b, and c independently sample source pages; styles may differ "
            "but always belong to the seen palette"
        ),
        "eval_image_triplets_per_pair": 16,
        "source_generator_sha256": source["generator_sha256"],
    }
    manifest_path = staging / "manifest.json"
    manifest_path.write_text(
        json.dumps(payload, indent=2, sort_keys=True) + "\n", encoding="utf-8"
    )
    (staging / "triplets.json").write_text(
        json.dumps(triplets, indent=2) + "\n", encoding="utf-8"
    )
    staging.rename(output_root)
    return output_root / "manifest.json"


def build_ood_specs(
    generation_seed: int = OOD_GENERATION_SEED,
    split_seed: int = OOD_SPLIT_SEED,
    counts: dict[str, int] | None = None,
) -> list[dict]:
    counts = OOD_COUNTS if counts is None else counts
    if set(counts) != set(OOD_COUNTS) or any(
        not isinstance(value, int) or value <= 0 for value in counts.values()
    ):
        raise ValueError("OOD split counts must be positive integers for adapt/val/test.")
    if generation_seed < 0 or split_seed < 0:
        raise ValueError("OOD seeds must be nonnegative.")

    total = sum(counts.values())
    split_rng = np.random.default_rng(split_seed)
    specs: list[dict] = []
    for style_id, style in enumerate(OOD_STYLES):
        rank_rng = np.random.default_rng(
            np.random.SeedSequence([generation_seed, style_id, 0])
        )
        ranks = sample_unique_ranks(rank_rng, total)
        order = split_rng.permutation(total)
        assignment: dict[int, str] = {}
        offset = 0
        for split in ("adapt", "val", "test"):
            for index in order[offset : offset + counts[split]]:
                assignment[int(index)] = split
            offset += counts[split]
        for page_index, rank in enumerate(ranks):
            text = unrank_hex(rank)
            split = assignment[page_index]
            specs.append(
                {
                    "path": f"{split}/{text}_{style}.png",
                    "split": split,
                    "style": style,
                    "text": text,
                    "page_index": page_index,
                    "permutation_rank": rank,
                    "page_seed": np.random.SeedSequence(
                        [generation_seed, style_id, 1, page_index]
                    ).generate_state(4).tolist(),
                }
            )
    return sorted(specs, key=lambda entry: entry["path"])


def _render_ood_page(task: tuple[str, dict]) -> dict:
    root, spec = task
    import cv2
    from matplotlib import colors

    cv2.setNumThreads(1)
    path = Path(root) / spec["path"]
    if path.exists():
        raise FileExistsError(path)
    office = NumberOffice(
        pagesize="16x1",
        patchsize="32x48",
        font=str(VVI_ROOT / "dataset/phonenums/fonts/ITCKRIST.TTF"),
    )
    rgb = tuple(int(value * 240 + 8) for value in colors.to_rgb(spec["style"]))
    office.typography.printer(
        spec["text"],
        font=office.font,
        fg=rgb,
        output_path=str(path),
        renderer_version=2,
        rng=np.random.RandomState(spec["page_seed"]),
    )
    with Image.open(path) as image:
        if image.mode != "RGB" or image.size != (512, 48):
            raise ValueError(f"Invalid generated image: {path}")
        image.load()
    return {**spec, "sha256": sha256(path)}


def generate_ood_dataset(
    output_root: Path,
    *,
    workers: int,
    generation_seed: int = OOD_GENERATION_SEED,
    split_seed: int = OOD_SPLIT_SEED,
    counts: dict[str, int] | None = None,
) -> Path:
    output_root = output_root.resolve()
    if output_root.exists():
        raise FileExistsError(f"Refusing to overwrite {output_root}")
    if workers < 1:
        raise ValueError("workers must be positive")
    counts = OOD_COUNTS if counts is None else counts
    specs = build_ood_specs(generation_seed, split_seed, counts)
    output_root.parent.mkdir(parents=True, exist_ok=True)
    staging = Path(
        tempfile.mkdtemp(prefix=f".{output_root.name}.building-", dir=output_root.parent)
    )
    for split in ("adapt", "val", "test"):
        (staging / split).mkdir()

    tasks = ((str(staging), spec) for spec in specs)
    entries: list[dict] = []
    if workers == 1:
        results = map(_render_ood_page, tasks)
        for index, entry in enumerate(results, 1):
            entries.append(entry)
            if index % 1000 == 0:
                print(f"Rendered OOD {index}/{len(specs)}", flush=True)
    else:
        with ProcessPoolExecutor(max_workers=workers) as pool:
            for index, entry in enumerate(
                pool.map(_render_ood_page, tasks, chunksize=16), 1
            ):
                entries.append(entry)
                if index % 1000 == 0:
                    print(f"Rendered OOD {index}/{len(specs)}", flush=True)

    expected_counts = {
        (split, style): count
        for split, count in counts.items()
        for style in OOD_STYLES
    }
    if Counter((entry["split"], entry["style"]) for entry in entries) != expected_counts:
        raise ValueError("Incorrect OOD style/split counts.")
    if len({entry["path"] for entry in entries}) != len(entries):
        raise ValueError("Repeated OOD paths across splits.")
    for entry in entries:
        if (
            len(entry["text"]) != len(C_LIST)
            or set(entry["text"]) != set(C_LIST)
            or Path(entry["path"]).parts
            != (
                entry["split"],
                f"{entry['text']}_{entry['style']}.png",
            )
        ):
            raise ValueError(f"Invalid OOD entry: {entry}")

    generator_path = Path(__file__).resolve()
    manifest = {
        "dataset": "HexDigitsV2OODColors",
        "version": 2,
        "renderer_version": 2,
        "generation_seed": generation_seed,
        "split_seed": split_seed,
        "styles": list(OOD_STYLES),
        "seen_styles": S_LIST,
        "style_sets_disjoint": set(OOD_STYLES).isdisjoint(S_LIST),
        "alphabet": ALPHABET,
        "label_values": {symbol: index for index, symbol in enumerate(C_LIST)},
        "page_size": [512, 48],
        "fragment_size": [32, 48],
        "pages_per_style": counts,
        "page_count": len(entries),
        "content_style_counts": {
            split: {
                symbol: {style: count for style in OOD_STYLES}
                for symbol in C_LIST
            }
            for split, count in counts.items()
        },
        "rng": (
            "Floyd rank sampling; independent SeedSequence(gen,style,1,page) "
            "renderer; independent split seed"
        ),
        "renderer": {
            "font_size": 48,
            "fit_to_bbox": False,
            "background_rgb": [245, 245, 245],
            "fixes": [
                "signed_float_noise_clip_then_uint8",
                "complete_blur_strips",
            ],
            "distortions": (
                "unchanged PhoneNumsV2 defaults; no clean targets; no glyph offsets"
            ),
        },
        "font_sha256": sha256(
            VVI_ROOT / "dataset/phonenums/fonts/ITCKRIST.TTF"
        ),
        "generator_sha256": sha256(generator_path),
        "source_sha256": {
            "hex_v2_generator": sha256(
                VVI_ROOT / "dataset/hex_digits/generate_v2.py"
            ),
            "number_office": sha256(
                VVI_ROOT / "dataset/phonenums/number_office.py"
            ),
            "typography": sha256(VVI_ROOT / "dataset/phonenums/typography.py"),
        },
        "dependencies": {
            name: importlib.metadata.version(name)
            for name in ("numpy", "Pillow", "opencv-python", "matplotlib")
        },
        "entries": entries,
    }
    (staging / "manifest.json").write_text(
        json.dumps(manifest, indent=2, sort_keys=True) + "\n", encoding="utf-8"
    )
    staging.rename(output_root)
    return output_root / "manifest.json"


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--source_root", default="../data/HexDigitsV2")
    parser.add_argument("--addition_root", default="../data/HexAdditionV2")
    parser.add_argument("--ood_root", default="../data/HexDigitsV2OODColors")
    parser.add_argument("--workers", type=int, default=4)
    args = parser.parse_args()
    if not socket.gethostname().startswith("ws-"):
        raise RuntimeError("Dataset generation is allowed only on a ws-* compute node.")

    source_root = (PROJECT_ROOT / args.source_root).resolve()
    addition_root = (PROJECT_ROOT / args.addition_root).resolve()
    ood_root = (PROJECT_ROOT / args.ood_root).resolve()
    addition_root.parent.mkdir(parents=True, exist_ok=True)
    print("ADDITION", generate_addition_view(source_root, addition_root), flush=True)
    print(
        "OOD",
        generate_ood_dataset(ood_root, workers=int(args.workers)),
        flush=True,
    )


if __name__ == "__main__":
    main()
