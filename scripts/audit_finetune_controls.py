"""Read-only H22/H23 acceptance from saved artifacts; SLURM allocation required."""
import csv
import json
import math
import os

import torch
import yaml

from audit_finetune_arithmetic import CONTROLS, paired_page_bootstrap
from audit_finetune_data_budget import page_paths, sha256
from audit_hex_finetune_comparison import ROOT, checkpoint_audit, compact_recognition


RUNS = {
    **{f"none{subset}": run for subset, run in enumerate(CONTROLS)},
    **{f"strong{subset}": f"20261025-1110__hex_rank2_finetune_codeRecon_1ppstyle_sub{subset}_addw0049_s0_10k"
       for subset in (0, 1)},
    **{f"weak{subset}": f"20261025-2241__hex_rank2_finetune_codeRecon_1ppstyle_sub{subset}_addw0005_s0_10k"
       for subset in (0, 1)},
    "full": "20261021-1730__hex_rank2_v3only_ood_randomtriplet_struct0_bs170_s0_10k",
    "bnfixed": "20261025-2241__hex_rank2_v3only_ood_randomtriplet_struct0_bnfixed_bs170_s0_10k",
    "oldhp": "20261025-2241__hex_rank2_v3only_ood_randomtriplet_struct0_oldhp_lr3e6_r3_bs170_s0_10k",
}


def read_json(path):
    return json.loads(path.read_text())


def normalized_config(directory):
    config = yaml.safe_load((directory / "config.yaml").read_text())
    config.setdefault("finetune_update_bn_stats", True)
    config.setdefault("finetune_recon_loss_weight", 1.0)
    config.setdefault("finetune_train_pages_per_style", 0)
    config.setdefault("finetune_subset_seed", 0)
    for key in ("run_name", "resolved_run_dir", "resolved_v3_config"):
        config.pop(key, None)
    return config


def main():
    assert os.environ.get("SLURM_JOB_ID"), "Run on a SLURM compute node, not login"
    torch.set_num_threads(1)
    output = ROOT / "experiment_records/posthoc/20261026_finetune_controls_acceptance"
    output.mkdir(parents=True, exist_ok=True)
    configs = {key: normalized_config(ROOT / "runs" / run) for key, run in RUNS.items()}
    config = configs["weak0"]
    source_path = ROOT / config["v3_checkpoint"]
    source_sha = sha256(source_path)
    assert source_sha == config["resolved_v3_checkpoint_sha256"]
    source = torch.load(source_path, map_location="cpu", weights_only=False)["model"]
    teacher_path = ROOT / config["source_plus_checkpoint"]
    teacher_sha = sha256(teacher_path)
    assert teacher_sha == config["resolved_teacher"]["sha256"]
    teacher = torch.load(teacher_path, map_location="cpu", weights_only=False)["addition_model"]
    differences = {}
    for left, right, allowed in (
        ("strong0", "weak0", {"plus_loss_weight"}),
        ("strong1", "weak1", {"plus_loss_weight"}),
        ("full", "bnfixed", {"finetune_update_bn_stats"}),
        ("full", "oldhp", {"v3_adaptation_learning_rate", "v3_adaptation_weight_decay",
                            "finetune_recon_loss_weight", "resolved_loss_config"}),
    ):
        a, b = configs[left], configs[right]
        changed = {k: [a.get(k), b.get(k)] for k in a.keys() | b.keys() if a.get(k) != b.get(k)}
        assert set(changed) == allowed, (left, right, changed)
        differences[f"{left}_to_{right}"] = changed
        for name in ("training_data_manifest.json", "validation_triplets.json"):
            if left == "full" and name == "training_data_manifest.json":
                # H16 predates manifest export and used the complete configured pool.
                manifest = read_json(ROOT / "runs" / RUNS[right] / name)
                pool = {str(p.resolve()) for p in (ROOT / a["ood_adapt_dir"]).glob("*.png")}
                assert {p["path"] for p in manifest["pages"]} == pool
                assert len(pool) == 2048 and manifest["selected_fragment_count"] == 32768
                assert manifest["source_manifest_sha256"] == sha256((ROOT / a["ood_adapt_dir"]).parent / "manifest.json")
                continue
            assert (ROOT / "runs" / RUNS[left] / name).read_bytes() == (ROOT / "runs" / RUNS[right] / name).read_bytes()

    results, summaries, table = {}, {}, []
    baseline = None
    for alias, run in RUNS.items():
        directory = ROOT / "runs" / run
        cfg = configs[alias]
        assert cfg["resolved_v3_checkpoint_sha256"] == source_sha
        summary = read_json(directory / "adaptation_summary.json")
        summaries[alias] = summary
        if baseline is None:
            baseline = summary["baseline"]
        rows = [json.loads(line) for line in (directory / "metrics.jsonl").read_text().splitlines()]
        assert [r["step"] for r in rows] == [0, 1, *range(250, 10001, 250)]
        selected = min(rows[1:], key=lambda r: r["val_objective"])["step"]
        assert selected == summary["best_step"] == read_json(directory / "best_1_evaluation.json")["step"]
        assert "Completed 10000 steps" in (directory / "train.log").read_text()
        arithmetic = cfg["adaptation_mode"] == "v3_frozen_operator_ood"
        for row in rows:
            assert math.isfinite(row["val_objective"])
            assert row["codebook_max_abs_drift"] == row["vq_grad_norm"] == 0
            if arithmetic:
                assert row["plus_max_abs_drift"] == row["plus_grad_norm"] == 0
                assert row["val_addition_count"] == 128
                assert row["val_label_majority_code_count"] == 136
            if alias == "bnfixed":
                assert row["bn_max_abs_drift"] == 0
            if row["step"]:
                expected = sum(row[f"optim_weighted_{name}_loss"] for name in
                               ("recon", "content", "style", "sample", "fragment", "commit"))
                expected += row.get("optim_weighted_arithmetic_loss", 0)
                assert math.isfinite(expected) and math.isclose(expected, row["optim_loss"], abs_tol=1e-6, rel_tol=1e-5)
                assert row["optim_image_count"] == 510
        result = {"run": run, "states": {}, "metric_rows": len(rows),
                  "min_active_codes": min(r["val_active_codes"] for r in rows),
                  "min_mlccr": min(r["mlccr_16"] for r in rows),
                  "min_majority_agreement": min(r["source_mapping_majority_agreement"] for r in rows),
                  "max_arithmetic_encoder_gradient_ratio": max(r.get("optim_arithmetic_to_v3_grad_ratio") or 0 for r in rows)}
        for state in ("baseline", "best", "final"):
            payload = summary[state]
            for domain in ("ood_test", "seen_test", "ood_val", "source_val"):
                assert page_paths(payload[domain]) == page_paths(baseline[domain]), (alias, state, domain)
            assert payload["ood_test"]["all_total"] == 32768
            assert payload["seen_test"]["all_total"] == 160000
            if state == "baseline":
                assert payload["ood_test"]["all_accuracy"] == baseline["ood_test"]["all_accuracy"]
                assert payload["seen_test"]["all_accuracy"] == baseline["seen_test"]["all_accuracy"]
                continue
            filename = "best_1.pt" if state == "best" else "latest.pt"
            check = checkpoint_audit(directory / filename, source)
            assert check["step"] == payload["step"]
            if alias == "bnfixed":
                assert all(check[f"{part}_bn"]["changed_buffers"] == 0 for part in ("encoder", "decoder"))
            if arithmetic:
                saved = torch.load(directory / filename, map_location="cpu", weights_only=False)
                check["teacher_exact"] = set(saved["addition_model"]) == set(teacher) and all(
                    torch.equal(v, saved["addition_model"][k]) for k, v in teacher.items())
                assert check["teacher_exact"]
                del saved
            confusion = payload["ood_test"]["confusion"]
            errors = [(i, j, n) for i, row in enumerate(confusion) for j, n in enumerate(row) if i != j and n]
            result["states"][state] = {
                "ood": compact_recognition(payload["ood_test"]), "old": compact_recognition(payload["seen_test"]),
                "checkpoint_audit": check, "addition": payload.get("ood_addition"),
                "largest_ood_errors": sorted(errors, key=lambda x: x[2], reverse=True)[:12],
                "per_style": payload["ood_test"]["per_style"],
            }
            record = {"arm": alias, "state": state, "step": payload["step"],
                      "ood": payload["ood_test"]["all_accuracy"], "old": payload["seen_test"]["all_accuracy"],
                      "ood_oracle": payload["ood_test"]["oracle_one_to_one_accuracy"],
                      "ood_val_recon": payload["ood_full_page_v3_loss"]["v3_recon_loss"],
                      "source_val_recon": payload["source_val_v3_loss"]["v3_recon_loss"],
                      "source_assignment": payload["source_assignment_agreement"]}
            for domain in ("ood", "source"):
                tag = f"{'best' if state == 'best' else 'final'}_step_{payload['step']:08d}"
                visual = read_json(directory / "vis" / f"{domain}_visuals_{tag}.json")
                result["states"][state][domain + "_visual_sample"] = {
                    "page_paths": visual["page_paths"], "recon_mse": visual["reconstruction"]["mean_mse"],
                    "foreground_color": visual.get("foreground_color")}
            table.append(record)
            print(json.dumps(record), flush=True)
        results[alias] = result
    del source, teacher

    deltas = {}
    for left, right in (("strong0", "weak0"), ("strong1", "weak1"),
                        ("none0", "weak0"), ("none1", "weak1"),
                        ("full", "bnfixed"), ("full", "oldhp")):
        deltas[f"{left}_to_{right}"] = {}
        for state in ("best", "final"):
            a, b = summaries[left][state], summaries[right][state]
            deltas[f"{left}_to_{right}"][state] = {
                "ood": paired_page_bootstrap(a["ood_test"], b["ood_test"]),
                "old_delta_pp": 100 * (b["seen_test"]["all_accuracy"] - a["seen_test"]["all_accuracy"])}
    mapping = read_json(ROOT / "runs" / RUNS["weak1"] / "source_code_to_letter_mapping_latest.json")
    audit = {"job_id": os.environ["SLURM_JOB_ID"], "source_sha256": source_sha, "teacher_sha256": teacher_sha,
             "completion_evidence": "terminal logs, 42 metric rows, best/latest checkpoint steps and final summaries",
             "scheduler_note": "Training sacct unavailable: slurmdbd connection refused; jobs no longer in squeue",
             "matched_config_differences": differences, "runs": results, "paired_deltas": deltas,
             "weak1_final_current_source_mapping": mapping}
    (output / "audit.json").write_text(json.dumps(audit, indent=2, allow_nan=False) + "\n")
    with (output / "comparison.csv").open("w", newline="") as stream:
        writer = csv.DictWriter(stream, fieldnames=list(table[0]))
        writer.writeheader()
        writer.writerows(table)
    print("FINETUNE_CONTROLS_AUDIT_PASS", output, flush=True)


if __name__ == "__main__":
    main()
