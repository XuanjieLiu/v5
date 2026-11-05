"""Generate old16 + new6 page domains, both exclusively in the OOD palette."""
import argparse
from collections import Counter
from concurrent.futures import ProcessPoolExecutor
import json
import os
from pathlib import Path
import tempfile

from generate_hex_datasets import (
    ALPHABET, OOD_STYLES, S_LIST, VVI_ROOT, _render_ood_page,
    _source_manifest, build_ood_specs, sha256,
)
from generate_hex_new_content import COUNTS, generate as generate_new


def old_specs(seed=20261101, counts=None):
    counts = COUNTS if counts is None else counts
    if set(counts) != set(COUNTS):
        raise ValueError("Require train/val/test page counts")
    entries = build_ood_specs(seed, seed + 1, {"adapt": counts["train"],
                                             "val": counts["val"], "test": counts["test"]})
    for entry in entries:
        if entry["split"] == "adapt":
            entry["split"] = "train"
            entry["path"] = str(Path("train") / Path(entry["path"]).name)
    return entries


def check_entries(entries, counts, alphabet):
    assert Counter((e["split"], e["style"]) for e in entries) == {
        (split, style): count for split, count in counts.items() for style in OOD_STYLES}
    assert len({Path(e["path"]).name for e in entries}) == len(entries)
    assert all(len(e["text"]) == len(alphabet) and set(e["text"]) == set(alphabet)
               for e in entries)
    if entries and "sha256" in entries[0]:
        assert len({e["sha256"] for e in entries}) == len(entries)


def generate(output, *, workers=4, seed=20261101, old_counts=None):
    if not os.environ.get("SLURM_JOB_ID"):
        raise RuntimeError("Dataset generation requires a compute allocation")
    output = Path(output).resolve()
    if output.exists():
        raise FileExistsError(output)
    if workers < 1 or seed < 0:
        raise ValueError("Require positive workers and nonnegative seed")
    source_path, source = _source_manifest(VVI_ROOT.parent / "data/HexDigitsV2")
    assert set(OOD_STYLES).isdisjoint(S_LIST)
    old_counts = dict(COUNTS if old_counts is None else old_counts)
    entries = old_specs(seed, old_counts)
    check_entries(entries, old_counts, ALPHABET)
    output.parent.mkdir(parents=True, exist_ok=True)
    staging = Path(tempfile.mkdtemp(prefix=f".{output.name}.building-", dir=output.parent))
    for split in old_counts:
        (staging / "old" / split).mkdir(parents=True)
    with ProcessPoolExecutor(max_workers=workers) as pool:
        rendered = []
        for i, entry in enumerate(pool.map(_render_ood_page,
                                           ((str(staging / "old"), e) for e in entries),
                                           chunksize=16), 1):
            rendered.append(entry)
            if i % 1000 == 0:
                print(f"OLD_CONTENT_OOD_RENDERED {i}/{len(entries)}", flush=True)
    check_entries(rendered, old_counts, ALPHABET)
    common = dict(renderer_version=2, styles=list(OOD_STYLES), seen_styles=S_LIST,
                  source_manifest=str(source_path), source_manifest_sha256=sha256(source_path),
                  font_sha256=sha256(VVI_ROOT / "dataset/phonenums/fonts/ITCKRIST.TTF"),
                  renderer_sha256=sha256(VVI_ROOT / "dataset/phonenums/typography.py"),
                  generator_sha256=sha256(Path(__file__)))
    old_manifest = dict(dataset="HexDigitsV2OldContentOOD", version=1,
                        alphabet=ALPHABET, pages_per_style=old_counts,
                        counts_per_content_style=old_counts, fragment_size=[32, 48],
                        page_size=[512, 48], seed=seed, split_seed=seed + 1,
                        entries=rendered, **common)
    (staging / "old/manifest.json").write_text(json.dumps(old_manifest, indent=2) + "\n")
    generate_new(staging / "new", workers, seed + 2, styles=OOD_STYLES)
    new_manifest = json.loads((staging / "new/manifest.json").read_text())
    check_entries(new_manifest["entries"], COUNTS, "ABCDEF")
    assert {e["sha256"] for e in rendered}.isdisjoint(e["sha256"] for e in new_manifest["entries"])
    manifest = dict(dataset="HexDigitsV2AllContentOODColors", version=1,
                    alphabet=ALPHABET + "ABCDEF", seed=seed, **common,
                    domains={domain: dict(path=domain, alphabet=data["alphabet"],
                                           manifest_sha256=sha256(staging / domain / "manifest.json"),
                                           pages_per_style=data["pages_per_style"])
                             for domain, data in (("old", old_manifest), ("new", new_manifest))},
                    original_old_pages_per_style=source["pages_per_style"],
                    renderer_policy="Original font/noise/blur; corrected v2 renderer; only OOD colors; no clean targets",
                    training_policy="Old/new refer to CONTENT, not STYLE; no old-style images in optimization")
    (staging / "manifest.json").write_text(json.dumps(manifest, indent=2) + "\n")
    staging.rename(output)
    print("ALL_CONTENT_OOD_DATA_PASS", output, flush=True)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", default="../data/HexDigitsV2AllContentOODColors")
    parser.add_argument("--workers", type=int, default=4)
    parser.add_argument("--seed", type=int, default=20261101)
    parser.add_argument("--old-train-pages", type=int, default=256)
    parser.add_argument("--old-val-pages", type=int, default=64)
    parser.add_argument("--old-test-pages", type=int, default=256)
    args = parser.parse_args()
    generate(args.output, workers=args.workers, seed=args.seed,
             old_counts=dict(train=args.old_train_pages, val=args.old_val_pages, test=args.old_test_pages))
