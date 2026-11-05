"""Read-only acceptance audit for matched one-image subset seeds; run in SLURM."""
from collections import Counter
import argparse
import csv
import json
import math
import os
from pathlib import Path

import torch
import yaml

from audit_finetune_data_budget import page_paths, sha256
from audit_hex_finetune_comparison import ROOT, checkpoint_audit, compact_recognition, read_json


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--run-dir", action="append", required=True)
    parser.add_argument("--output-dir", required=True)
    args = parser.parse_args()
    if not os.environ.get("SLURM_JOB_ID"):
        raise RuntimeError("Run this audit inside SLURM, never on the login node")
    torch.set_num_threads(1)
    directories = [(ROOT / p).resolve() for p in args.run_dir]
    assert len(directories) >= 2 and len(set(directories)) == len(directories)
    reference_config = yaml.safe_load((directories[0] / "config.yaml").read_text())
    reference_summary = read_json(directories[0] / "adaptation_summary.json")
    source_path = ROOT / reference_config["v3_checkpoint"]
    source_hash = sha256(source_path)
    source = torch.load(source_path, map_location="cpu", weights_only=False)["model"]
    results, comparison, per_style = [], [], []
    seeds = set()
    for directory in directories:
        config = yaml.safe_load((directory / "config.yaml").read_text())
        differences = {k for k in config.keys() | reference_config.keys()
                       if config.get(k) != reference_config.get(k)}
        assert differences <= {"run_name", "resolved_run_dir", "resolved_v3_config", "finetune_subset_seed"}
        seed = config["finetune_subset_seed"]
        assert seed not in seeds
        seeds.add(seed)
        assert config["finetune_train_pages_per_style"] == 1
        assert config["resolved_v3_checkpoint_sha256"] == source_hash
        hashes = {}
        for name in ("validation_triplets.json", "v3_effective_config.yaml"):
            hashes[name] = sha256(directory / name)
            assert hashes[name] == sha256(directories[0] / name)
        summary = read_json(directory / "adaptation_summary.json")
        assert summary["baseline"] == reference_summary["baseline"]
        manifest = read_json(directory / "training_data_manifest.json")
        assert manifest["subset_seed"] == seed
        assert manifest["selected_page_count"] == 8 and manifest["selected_fragment_count"] == 128
        assert set(manifest["style_page_counts"].values()) == {1}
        assert len(manifest["color_character_counts"]) == 8
        assert all(len(counts) == 16 and set(counts.values()) == {1}
                   for counts in manifest["color_character_counts"].values())
        assert manifest["full_batches_per_traversal"] == 12
        names = {Path(p["path"]).name for p in manifest["pages"]}
        assert len(names) == 8
        for split in ("ood_val_dir", "ood_test_dir"):
            assert names.isdisjoint(p.name for p in (ROOT / config[split]).glob("*.png"))
        rows = [json.loads(line) for line in (directory / "metrics.jsonl").read_text().splitlines()]
        assert [r["step"] for r in rows] == [0, 1, *range(250, 10001, 250)]
        for row in rows:
            assert math.isfinite(row["val_objective"])
            assert row["codebook_max_abs_drift"] == row["vq_grad_norm"] == 0
            if row["step"] == 0:
                continue
            assert row["optim_image_count"] == 510
            parts = [row[f"optim_weighted_{name}_loss"] for name in
                     ("recon", "content", "style", "sample", "fragment", "commit")]
            assert all(math.isfinite(x) for x in parts) and parts[1:5] == [0, 0, 0, 0]
            assert math.isclose(sum(parts), row["optim_loss"], rel_tol=1e-5, abs_tol=1e-6)
        assert min(rows[1:], key=lambda r: r["val_objective"])["step"] == summary["best_step"]
        initial_map = read_json(directory / "source_code_to_letter_mapping_initial.json")["code_to_symbol"]
        changes = []
        for row in rows[1:]:
            current = read_json(directory / f"source_code_to_letter_mapping_step_{row['step']}.json")
            assert current["label_samples_balanced"]
            remapped = {k: {"initial": initial_map.get(k), "current": v}
                        for k, v in current["code_to_symbol"].items() if initial_map.get(k) != v}
            if remapped:
                changes.append({"step": row["step"], "changed_codes": remapped})
        result = {"run": directory.name, "subset_seed": seed, "training_seed": config["seed"],
                  "metric_rows": len(rows), "selected_step": summary["best_step"],
                  "training_pages": manifest["pages"], "identical_file_hashes": hashes,
                  "mapping_changes": changes, "states": {}}
        for state_name, key in (("initial", "baseline"), ("best", "best"), ("final", "final")):
            payload = summary[key]
            step = payload["step"]
            for domain in ("ood_val", "ood_test", "seen_test", "source_val"):
                assert page_paths(payload[domain]) == page_paths(reference_summary["baseline"][domain])
            assert payload["ood_test"]["all_total"] == 32768
            assert set(Counter(p["style"] for p in payload["ood_test"]["page_records"]).values()) == {256}
            state = {domain: compact_recognition(payload[domain]) for domain in ("ood_test", "seen_test")}
            state.update(step=step, ood_per_style=payload["ood_test"]["per_style"],
                         ood_confusion=payload["ood_test"]["confusion"],
                         ood_val_recon=payload["ood_full_page_v3_loss"]["v3_recon_loss"],
                         source_val_recon=payload["source_val_v3_loss"]["v3_recon_loss"],
                         source_assignment_agreement=payload["source_assignment_agreement"],
                         source_mapping_agreement=payload["source_mapping_majority_agreement"])
            if state_name != "initial":
                state["checkpoint_audit"] = checkpoint_audit(
                    directory / ("best_1.pt" if state_name == "best" else "latest.pt"), source)
                assert state["checkpoint_audit"]["step"] == step
            result["states"][state_name] = state
            record = {"subset_seed": seed, "state": state_name, "step": step,
                      "ood_accuracy": state["ood_test"]["all_accuracy"],
                      "ood_fixed_accuracy": state["ood_test"]["fixed_all_accuracy"],
                      "ood_errors": 32768 - state["ood_test"]["all_correct"],
                      "pink_accuracy": state["ood_per_style"]["pink"]["all_accuracy"],
                      "seen_accuracy": state["seen_test"]["all_accuracy"],
                      "ood_val_recon": state["ood_val_recon"],
                      "source_val_recon": state["source_val_recon"],
                      "source_assignment_agreement": state["source_assignment_agreement"]}
            comparison.append(record)
            print(json.dumps(record), flush=True)
            for style, counts in state["ood_per_style"].items():
                per_style.append({"subset_seed": seed, "state": state_name, "step": step, "style": style,
                                  "accuracy": counts["all_accuracy"], "correct": counts["all_correct"],
                                  "total": counts["all_total"]})
        results.append(result)
    output = ROOT / args.output_dir
    output.mkdir(parents=True, exist_ok=True)
    audit = {"job_id": os.environ["SLURM_JOB_ID"], "protocol": "saved artifacts only; no model execution",
             "source_checkpoint_sha256": source_hash, "identical_evaluation_pools": True,
             "balanced_one_image_per_color_symbol": True, "runs": results}
    (output / "audit.json").write_text(json.dumps(audit, indent=2, allow_nan=False) + "\n")
    for name, records in (("comparison.csv", comparison), ("per_style.csv", per_style)):
        with (output / name).open("w", newline="") as stream:
            writer = csv.DictWriter(stream, fieldnames=list(records[0]))
            writer.writeheader()
            writer.writerows(records)
    print("SUBSET_SEED_AUDIT_PASS", output, flush=True)


if __name__ == "__main__":
    main()
