"""Audit the matched H16/H17 data-budget experiment from saved artifacts only."""
from __future__ import annotations

from collections import Counter
import argparse
import csv
import hashlib
import json
import math
import os
from pathlib import Path

import torch
import yaml

from audit_hex_finetune_comparison import (
    ROOT, checkpoint_audit, compact_recognition, read_json,
)


RUNS = {
    256: "20261021-1730__hex_rank2_v3only_ood_randomtriplet_struct0_bs170_s0_10k",
    16: "20261023-1040__hex_rank2_v3only_ood_randomtriplet_struct0_16ppstyle_bs170_s0_10k",
}


def sha256(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def page_paths(payload):
    return [page["page_path"] for page in payload["page_records"]]


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--extra-run-dir", action="append", default=[])
    parser.add_argument("--output-dir", default="experiment_records/posthoc/20261024_finetune_data_budget")
    args = parser.parse_args()
    if not os.environ.get("SLURM_JOB_ID"):
        raise RuntimeError("Run this audit inside SLURM, never on the login node")
    torch.set_num_threads(1)
    dirs = {size: ROOT / "runs" / name for size, name in RUNS.items()}
    for path in args.extra_run_dir:
        directory = (ROOT / path).resolve()
        size = int(yaml.safe_load((directory / "config.yaml").read_text())["finetune_train_pages_per_style"])
        if size in dirs:
            raise ValueError(f"Duplicate training budget: {size}")
        dirs[size] = directory
    configs = {size: yaml.safe_load((path / "config.yaml").read_text()) for size, path in dirs.items()}
    summaries = {size: read_json(path / "adaptation_summary.json") for size, path in dirs.items()}
    config_differences = {key for key in configs[16].keys() | configs[256].keys()
                          if configs[16].get(key) != configs[256].get(key)}
    assert config_differences == {
        "run_name", "resolved_run_dir", "resolved_v3_config",
        "finetune_train_pages_per_style", "finetune_subset_seed",
    }, config_differences
    for size, config in configs.items():
        differences = {key for key in config.keys() | configs[256].keys()
                       if config.get(key) != configs[256].get(key)}
        assert differences <= config_differences, (size, differences)
    hashes = {}
    for name in ("validation_triplets.json", "v3_effective_config.yaml"):
        hashes[name] = sha256(dirs[16] / name)
        assert all(hashes[name] == sha256(path / name) for path in dirs.values()), name

    reference = summaries[256]["baseline"]
    assert all(summary["baseline"] == reference for summary in summaries.values())
    pools = {}
    for domain in ("ood_val", "ood_test", "seen_test", "source_val"):
        paths = page_paths(reference[domain])
        assert len(paths) == len(set(paths))
        for summary in summaries.values():
            for state in ("baseline", "best", "final"):
                assert page_paths(summary[state][domain]) == paths, (domain, state)
        style_counts = Counter(p["style"] for p in reference[domain]["page_records"])
        assert all(p["all_total"] == 16 for p in reference[domain]["page_records"])
        pools[domain] = {
            "pages": len(paths), "fragments": reference[domain]["all_total"],
            "ordered_paths_sha256": hashlib.sha256("\n".join(paths).encode()).hexdigest(),
            "style_page_counts": dict(sorted(style_counts.items())),
        }
    assert pools["ood_test"]["pages"] == 2048
    assert set(pools["ood_test"]["style_page_counts"].values()) == {256}

    manifest = read_json(dirs[16] / "training_data_manifest.json")
    selected = {p["path"] for p in manifest["pages"]}
    train_dir = ROOT / configs[16]["ood_adapt_dir"]
    available = {str(p.resolve()) for p in train_dir.glob("*.png")}
    assert len(available) == 2048 and len(selected) == 128 and selected <= available
    assert manifest["selected_fragment_count"] == 2048
    assert set(manifest["style_page_counts"].values()) == {16}
    assert all(set(counts.values()) == {16} and len(counts) == 16
               for counts in manifest["color_character_counts"].values())
    assert manifest["triplet_draws_per_traversal"] == 2048
    assert manifest["full_batches_per_traversal"] == 12
    assert sha256(train_dir.parent / "manifest.json") == manifest["source_manifest_sha256"]
    # Check complete splits, not only the capped validation pages used by metrics.
    split_names = {split: {p.name for p in (train_dir.parent / split).glob("*.png")}
                   for split in ("adapt", "val", "test")}
    for left, right in (("adapt", "val"), ("adapt", "test"), ("val", "test")):
        assert split_names[left].isdisjoint(split_names[right]), (left, right)
    previous = available
    for size in sorted((size for size in dirs if size < 256), reverse=True):
        subset = read_json(dirs[size] / "training_data_manifest.json")
        paths = {page["path"] for page in subset["pages"]}
        assert len(paths) == 8 * size and paths <= previous
        assert subset["selected_fragment_count"] == 128 * size
        assert subset["triplet_draws_per_traversal"] == 2048
        assert subset["full_batches_per_traversal"] == 12
        assert subset["source_manifest_sha256"] == manifest["source_manifest_sha256"]
        assert set(subset["style_page_counts"].values()) == {size}
        assert len(subset["color_character_counts"]) == 8
        assert all(set(counts.values()) == {size} and len(counts) == 16
                   for counts in subset["color_character_counts"].values())
        previous = paths

    source_path = ROOT / configs[16]["v3_checkpoint"]
    source_hash = sha256(source_path)
    assert all(cfg["resolved_v3_checkpoint_sha256"] == source_hash for cfg in configs.values())
    source = torch.load(source_path, map_location="cpu", weights_only=False)["model"]
    results, table = {}, []
    visual_paths = {}
    for size, directory in dirs.items():
        summary = summaries[size]
        rows = [json.loads(line) for line in (directory / "metrics.jsonl").read_text().splitlines()]
        assert [r["step"] for r in rows] == [0, 1, *range(250, 10001, 250)]
        for row in rows:
            assert math.isfinite(row["val_objective"])
            assert row["codebook_max_abs_drift"] == row["vq_grad_norm"] == 0
            if row["step"] == 0:
                continue
            assert row["optim_image_count"] == 510
            components = [row[f"optim_weighted_{name}_loss"] for name in
                          ("recon", "content", "style", "sample", "fragment", "commit")]
            assert all(math.isfinite(value) for value in components)
            assert math.isclose(sum(components), row["optim_loss"], abs_tol=1e-6, rel_tol=1e-5)
            assert components[1:5] == [0, 0, 0, 0]
        selected_step = min(rows, key=lambda r: r["val_objective"])["step"]
        assert selected_step == summary["best_step"]
        result = {"run": directory.name, "metric_rows": len(rows), "best_step": selected_step,
                  "first_validation_threshold_step": {
                      str(t): next((r["step"] for r in rows if r["val_all_accuracy"] >= t), None)
                      for t in (.99, .999, 1.0)}, "states": {}}
        for state_name, payload_key in (("initial", "baseline"), ("best", "best"), ("final", "final")):
            payload = summary[payload_key]
            step = payload["step"]
            state = {key: compact_recognition(payload[key]) for key in ("ood_test", "seen_test")}
            state.update({
                "step": step, "ood_per_style": payload["ood_test"]["per_style"],
                "ood_confusion": payload["ood_test"]["confusion"],
                "ood_full_page_val_recon": payload["ood_full_page_v3_loss"]["v3_recon_loss"],
                "source_val_recon": payload["source_val_v3_loss"]["v3_recon_loss"],
                "source_assignment_agreement": payload["source_assignment_agreement"],
            })
            for domain in ("ood", "source"):
                tag = "baseline" if state_name == "initial" else f"{state_name}_step_{step:08d}"
                visual = read_json(directory / "vis" / f"{domain}_visuals_{tag}.json")
                paths = visual["page_paths"]
                assert paths == visual_paths.setdefault(domain, paths)
                state[domain + "_visual"] = {
                    "mse": visual["reconstruction"]["mean_mse"],
                    "chroma_rmse": visual["foreground_color"]["foreground_chroma_rmse"],
                }
            if state_name != "initial":
                filename = "best_1.pt" if state_name == "best" else "latest.pt"
                state["checkpoint_audit"] = checkpoint_audit(directory / filename, source)
                assert state["checkpoint_audit"]["step"] == step
            result["states"][state_name] = state
            table.append({
                "pages_per_style": size, "state": state_name, "step": step,
                "ood_accuracy": state["ood_test"]["all_accuracy"],
                "ood_errors": state["ood_test"]["all_total"] - state["ood_test"]["all_correct"],
                "seen_accuracy": state["seen_test"]["all_accuracy"],
                "ood_full_page_val_recon": state["ood_full_page_val_recon"],
                "source_val_recon": state["source_val_recon"],
                "ood_visual_chroma_rmse": state["ood_visual"]["chroma_rmse"],
                "source_visual_chroma_rmse": state["source_visual"]["chroma_rmse"],
            })
        results[size] = result
    output = ROOT / args.output_dir
    output.mkdir(parents=True, exist_ok=True)
    audit = {"job_id": os.environ["SLURM_JOB_ID"], "protocol": "saved artifacts only; no model execution",
             "source_checkpoint_sha256": source_hash, "config_differences": sorted(config_differences),
             "identical_files_sha256": hashes, "identical_evaluation_pools": pools,
             "training_subset_balanced_and_split_disjoint": True,
             "visual_page_paths": visual_paths, "runs": results}
    (output / "audit.json").write_text(json.dumps(audit, indent=2, allow_nan=False) + "\n")
    with (output / "comparison.csv").open("w") as stream:
        writer = csv.DictWriter(stream, fieldnames=list(table[0]))
        writer.writeheader()
        writer.writerows(table)
    for row in table:
        print(json.dumps(row), flush=True)
    print("AUDIT_PASS", output, flush=True)


if __name__ == "__main__":
    main()
