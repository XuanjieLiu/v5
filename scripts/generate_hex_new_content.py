"""Uppercase A-F pages using the corrected HEX renderer (SLURM only)."""
import argparse
from collections import Counter
from concurrent.futures import ProcessPoolExecutor
import itertools
import json
import os
from pathlib import Path
import tempfile

import numpy as np
from PIL import Image

from generate_hex_datasets import VVI_ROOT, S_LIST, _source_manifest, sha256


SYMBOLS = "ABCDEF"
COUNTS = {"train": 256, "val": 64, "test": 256}


def specs(seed=20261031, counts=None, styles=None):
    counts = COUNTS if counts is None else counts
    styles = S_LIST if styles is None else list(styles)
    if not styles or len(set(styles)) != len(styles):
        raise ValueError("Require distinct style names")
    if set(counts) != set(COUNTS) or any(type(n) is not int or n <= 0 for n in counts.values()):
        raise ValueError("Require positive train/val/test page counts")
    permutations = ["".join(p) for p in itertools.permutations(SYMBOLS)]
    if sum(counts.values()) > len(permutations):
        raise ValueError("Only 720 distinct six-symbol permutations are available per style")
    result = []
    for style_id, style in enumerate(styles):
        rng = np.random.default_rng(np.random.SeedSequence([seed, style_id]))
        order = rng.permutation(len(permutations))
        offset = 0
        for split, count in counts.items():
            for idx in range(offset, offset + count):
                text = permutations[order[idx]]
                result.append(dict(path=f"{split}/{text}_{style}.png", text=text,
                                   split=split, style=style,
                                   seed=np.random.SeedSequence([seed, style_id, idx, 1]).generate_state(4).tolist()))
            offset += count
    return result


def render(task):
    root, spec = task
    import cv2
    from matplotlib import colors
    from dataset.phonenums.number_office import NumberOffice
    cv2.setNumThreads(1)
    office = NumberOffice(pagesize="6x1", patchsize="32x48",
                          font=str(VVI_ROOT / "dataset/phonenums/fonts/ITCKRIST.TTF"))
    path = Path(root) / spec["path"]
    office.typography.printer(spec["text"], font=office.font,
                              fg=tuple(int(v * 240 + 8) for v in colors.to_rgb(spec["style"])),
                              output_path=str(path), renderer_version=2,
                              rng=np.random.RandomState(spec["seed"]))
    with Image.open(path) as image:
        assert image.mode == "RGB" and image.size == (192, 48)
    return {**spec, "sha256": sha256(path)}


def generate(output, workers=4, seed=20261031, *, styles=None, counts=None):
    if not os.environ.get("SLURM_JOB_ID"):
        raise RuntimeError("Allocate a compute node before generating data")
    output = Path(output).resolve()
    if output.exists():
        raise FileExistsError(output)
    styles = S_LIST if styles is None else list(styles)
    counts = COUNTS if counts is None else counts
    page_specs = specs(seed, counts, styles)
    source, manifest = _source_manifest(VVI_ROOT.parent / "data/HexDigitsV2")
    output.parent.mkdir(parents=True, exist_ok=True)
    staging = Path(tempfile.mkdtemp(prefix=f".{output.name}.building-", dir=output.parent))
    for split in counts:
        (staging / split).mkdir()
    with ProcessPoolExecutor(max_workers=workers) as pool:
        entries = list(pool.map(render, ((str(staging), s) for s in page_specs), chunksize=16))
    assert len({e["path"].split("/", 1)[1] for e in entries}) == len(entries)
    assert len({e["sha256"] for e in entries}) == len(entries)
    assert Counter((e["split"], e["style"]) for e in entries) == {
        (split, style): count for split, count in counts.items() for style in styles}
    payload = dict(dataset="HexDigitsV2NewContent", version=1, renderer_version=2,
                   alphabet=SYMBOLS, old_alphabet=manifest["alphabet"], styles=styles,
                   seed=seed, pages_per_style=counts, fragment_size=[32, 48], page_size=[192, 48],
                   source_manifest=str(source), source_manifest_sha256=sha256(source),
                   generator_sha256=sha256(Path(__file__)),
                   font_sha256=sha256(VVI_ROOT / "dataset/phonenums/fonts/ITCKRIST.TTF"),
                   renderer_sha256=sha256(VVI_ROOT / "dataset/phonenums/typography.py"),
                   counts_per_content_style=counts, entries=entries)
    (staging / "manifest.json").write_text(json.dumps(payload, indent=2) + "\n")
    staging.rename(output)
    print("NEW_CONTENT_DATA_PASS", output, len(entries), "pages", flush=True)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", default="../data/HexDigitsV2NewContent")
    parser.add_argument("--workers", type=int, default=4)
    args = parser.parse_args()
    generate(args.output, args.workers)
