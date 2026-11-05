"""H21 matched acceptance and read-only operator evaluation; SLURM only."""
import argparse
import csv
import json
import math
import os
from pathlib import Path

import numpy as np
import torch
import yaml

from audit_finetune_data_budget import page_paths, sha256
from audit_hex_finetune_comparison import ROOT, checkpoint_audit, compact_recognition, read_json


CONTROLS = (
    "20261024-2136__hex_rank2_v3only_ood_randomtriplet_struct0_1ppstyle_bs170_s0_10k",
    "20261025-1000__hex_rank2_v3only_ood_randomtriplet_struct0_1ppstyle_sub1_bs170_s0_10k",
)


def paired_page_bootstrap(control, treatment, seed=20261025):
    """Condition on fitted models; pair pages and preserve all eight style strata."""
    left, right = control["page_records"], treatment["page_records"]
    assert page_paths(control) == page_paths(treatment)
    rng = np.random.default_rng(seed)
    samples = np.zeros(2000)
    styles = sorted({p["style"] for p in left})
    for style in styles:
        delta = np.array([(b["all_correct"] - a["all_correct"]) / a["all_total"]
                          for a, b in zip(left, right) if a["style"] == style])
        assert len(delta) == 256
        samples += delta[rng.integers(len(delta), size=(len(samples), len(delta)))].mean(1) / len(styles)
    return {"delta_pp": 100 * (treatment["all_accuracy"] - control["all_accuracy"]),
            "ci95_pp": (100 * np.quantile(samples, [.025, .975])).tolist(),
            "unit": "paired test page, stratified by style; conditional on fitted checkpoints",
            "replicates": len(samples), "seed": seed}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output-dir", required=True)
    parser.add_argument("--evaluate-addition", action="store_true")
    args = parser.parse_args()
    assert os.environ.get("SLURM_JOB_ID"), "Never run audits on the login node"
    torch.set_num_threads(1)
    output = ROOT / args.output_dir
    output.mkdir(parents=True, exist_ok=True)
    results, table, deltas = [], [], []
    for subset, control_name in enumerate(CONTROLS):
        treatment_name = f"20261025-1110__hex_rank2_finetune_codeRecon_1ppstyle_sub{subset}_addw0049_s0_10k"
        directories = {"control": ROOT / "runs" / control_name, "arithmetic": ROOT / "runs" / treatment_name}
        configs = {arm: yaml.safe_load((directory / "config.yaml").read_text()) for arm, directory in directories.items()}
        summaries = {arm: read_json(directory / "adaptation_summary.json") for arm, directory in directories.items()}
        config = configs["arithmetic"]
        differences = {k for k in config.keys() | configs["control"].keys()
                       if config.get(k) != configs["control"].get(k)}
        assert differences <= {"adaptation_mode", "source_plus_checkpoint", "plus_loss_weight", "target_grad_weight",
                               "resolved_teacher", "run_name", "resolved_run_dir", "resolved_v3_config"}, differences
        assert config["plus_loss_weight"] == .0049 and config["target_grad_weight"] == 1
        assert config["seed"] == 0 and config["finetune_subset_seed"] == subset
        for name in ("training_data_manifest.json", "validation_triplets.json", "v3_effective_config.yaml"):
            assert (directories["control"] / name).read_bytes() == (directories["arithmetic"] / name).read_bytes(), name
        baseline = {k: v for k, v in summaries["arithmetic"]["baseline"].items()
                    if k not in {"ood_addition", "combined_val_objective"}}
        assert baseline == summaries["control"]["baseline"]
        source_path = ROOT / config["v3_checkpoint"]
        assert sha256(source_path) == config["resolved_v3_checkpoint_sha256"]
        source = torch.load(source_path, map_location="cpu", weights_only=False)["model"]
        teacher_path = Path(config["resolved_teacher"]["path"])
        assert sha256(teacher_path) == config["resolved_teacher"]["sha256"]
        teacher_state = torch.load(teacher_path, map_location="cpu", weights_only=False)["addition_model"]
        first_losses = []
        for arm, directory in directories.items():
            summary = summaries[arm]
            rows = [json.loads(line) for line in (directory / "metrics.jsonl").read_text().splitlines()]
            assert [r["step"] for r in rows] == [0, 1, *range(250, 10001, 250)]
            assert min(rows[1:], key=lambda r: r["val_objective"])["step"] == summary["best_step"] == 500
            first_losses.append(rows[1]["optim_ood_v3_total_loss"])
            for row in rows:
                assert math.isfinite(row["val_objective"])
                assert row["codebook_max_abs_drift"] == row["vq_grad_norm"] == 0
                if arm == "arithmetic":
                    assert row["plus_max_abs_drift"] == row["plus_grad_norm"] == 0
                    assert row["val_addition_count"] == 128
                    assert row["val_label_majority_code_count"] == 136
                if row["step"]:
                    assert row["optim_image_count"] == 510
                    expected = sum(row[f"optim_weighted_{name}_loss"] for name in
                                   ("recon", "content", "style", "sample", "fragment", "commit"))
                    expected += row.get("optim_weighted_arithmetic_loss", 0)
                    assert math.isfinite(expected) and math.isclose(expected, row["optim_loss"], rel_tol=1e-5, abs_tol=1e-6)
            result = {"subset_seed": subset, "arm": arm, "run": directory.name, "states": {},
                      "min_mapping_agreement": min(r["source_mapping_majority_agreement"] for r in rows),
                      "min_mlccr": min(r["mlccr_16"] for r in rows),
                      "min_active_codes": min(r["val_active_codes"] for r in rows),
                      "max_arithmetic_gradient_ratio": max(r.get("optim_arithmetic_to_v3_grad_ratio") or 0 for r in rows)}
            for state in ("best", "final"):
                payload = summary[state]
                for domain in ("ood_test", "seen_test", "ood_val", "source_val"):
                    assert page_paths(payload[domain]) == page_paths(baseline[domain])
                filename = "best_1.pt" if state == "best" else "latest.pt"
                check = checkpoint_audit(directory / filename, source)
                assert check["step"] == payload["step"]
                if arm == "arithmetic":
                    saved = torch.load(directory / filename, map_location="cpu", weights_only=False)
                    check["teacher_exact"] = all(torch.equal(v, saved["addition_model"][k]) for k, v in teacher_state.items())
                    assert check["teacher_exact"]
                    del saved
                confusion = payload["ood_test"]["confusion"]
                result["states"][state] = {
                    "ood": compact_recognition(payload["ood_test"]), "seen": compact_recognition(payload["seen_test"]),
                    "checkpoint_audit": check, "addition": payload.get("ood_addition"),
                    "ood_confusion": confusion, "ood_per_style": payload["ood_test"]["per_style"],
                }
                record = dict(subset_seed=subset, arm=arm, state=state, step=payload["step"],
                              ood_accuracy=payload["ood_test"]["all_accuracy"],
                              seen_accuracy=payload["seen_test"]["all_accuracy"],
                              ood_errors=payload["ood_test"]["all_total"] - payload["ood_test"]["all_correct"],
                              pink_accuracy=payload["ood_test"]["per_style"]["pink"]["all_accuracy"],
                              five_a_errors=confusion[5][10] + confusion[10][5],
                              ood_val_recon=payload["ood_full_page_v3_loss"]["v3_recon_loss"],
                              source_val_recon=payload["source_val_v3_loss"]["v3_recon_loss"],
                              source_assignment_agreement=payload["source_assignment_agreement"])
                table.append(record)
                print(json.dumps(record), flush=True)
            results.append(result)
        assert first_losses[0] == first_losses[1]
        for state in ("best", "final"):
            left, right = summaries["control"][state], summaries["arithmetic"][state]
            delta = {"subset_seed": subset, "state": state, "ood": paired_page_bootstrap(left["ood_test"], right["ood_test"]),
                     "seen_delta_pp": 100 * (right["seen_test"]["all_accuracy"] - left["seen_test"]["all_accuracy"])}
            deltas.append(delta)
            print(json.dumps(delta), flush=True)

        if args.evaluate_addition:
            from src.adapt import estimate_adaptation_source_mapping, mapping_to_int_labels, _state_snapshot, _max_state_drift
            from src.finetune_v3 import build_finetune_model
            from src.pipelines.frozen_operator import build_finetune_teacher, evaluate_frozen_operator
            from src.pipelines.v3_finetuning import make_random_style_finetune_loader
            from src.train import setup_seed

            assert torch.cuda.is_available()
            setup_seed(config["seed"])
            scratch = output / f"model_sub{subset}"
            scratch.mkdir(exist_ok=True)
            v3, _ = build_finetune_model(dict(config), scratch, torch.device("cuda"))
            teacher = build_finetune_teacher(v3, dict(config))
            teacher_initial = _state_snapshot(teacher)
            fixed = mapping_to_int_labels(read_json(directories["control"] / "source_code_to_letter_mapping_initial.json"))
            loader = make_random_style_finetune_loader(config, ROOT / config["ood_val_dir"], training=False)
            for result in results[-2:]:
                directory = directories[result["arm"]]
                for state in ("best", "final"):
                    filename = "best_1.pt" if state == "best" else "latest.pt"
                    saved = torch.load(directory / filename, map_location="cpu", weights_only=False)
                    v3.model.load_state_dict(saved["v3_model"], strict=True)
                    del saved
                    v3.eval()
                    initial = _state_snapshot(v3.model)
                    mapping = estimate_adaptation_source_mapping(v3, config)
                    measured = evaluate_frozen_operator(v3, teacher, loader, config, mapping, fixed)
                    assert _max_state_drift(v3.model, initial) == _max_state_drift(teacher, teacher_initial) == 0
                    assert all(p.grad is None for p in v3.model.parameters())
                    assert all(p.grad is None for p in teacher.parameters())
                    stored = result["states"][state]["addition"]
                    if stored is not None:
                        for key, value in stored.items():
                            assert math.isclose(value, measured[key], rel_tol=1e-6, abs_tol=1e-9), key
                    result["states"][state]["posthoc_addition"] = measured
                    print("READ_ONLY_ADDITION", subset, result["arm"], state, json.dumps(measured), flush=True)
                    del initial
            del v3, teacher, teacher_initial
            torch.cuda.empty_cache()
    audit = {"job_id": os.environ["SLURM_JOB_ID"], "protocol": "matched artifact audit + optional read-only GPU validation addition",
             "runs": results, "paired_deltas": deltas, "identical_eval_and_training_manifests": True}
    (output / "audit.json").write_text(json.dumps(audit, indent=2, allow_nan=False) + "\n")
    with (output / "comparison.csv").open("w", newline="") as stream:
        writer = csv.DictWriter(stream, fieldnames=list(table[0]))
        writer.writeheader()
        writer.writerows(table)
    print("MATCHED_ARITHMETIC_AUDIT_PASS", output, flush=True)


if __name__ == "__main__":
    main()
