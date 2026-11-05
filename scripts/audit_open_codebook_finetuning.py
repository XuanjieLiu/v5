"""H24 matched 2x2 acceptance and read-only operator probes; SLURM GPU only."""
import csv
import json
import math
import os
from pathlib import Path
from tempfile import TemporaryDirectory

import torch
import yaml

from audit_finetune_arithmetic import paired_page_bootstrap
from audit_finetune_data_budget import page_paths, sha256
from audit_hex_finetune_comparison import ROOT, read_json
from src.adapt import (_max_state_drift, _state_snapshot, estimate_adaptation_source_mapping,
                       mapping_to_int_labels)
from src.data import enumerate_int_triplets
from src.eval import majority_label_code_consistency_from_mapping
from src.finetune_v3 import build_finetune_model, resolve_finetune_config
from src.pipelines.frozen_operator import build_finetune_teacher, evaluate_frozen_operator
from src.pipelines.v3_finetuning import make_random_style_finetune_loader


RUNS = {
    "frozen_noadd": "20261025-1000__hex_rank2_v3only_ood_randomtriplet_struct0_1ppstyle_sub1_bs170_s0_10k",
    "frozen_plus": "20261025-1110__hex_rank2_finetune_codeRecon_1ppstyle_sub1_addw0049_s0_10k",
    "open_noadd": "20261031-1118__hex_rank2_v3only_1ppstyle_sub1_opencb_s0_10k",
    "open_plus": "20261031-1118__hex_rank2_finetune_codeRecon_1ppstyle_sub1_addw0049_opencb_s0_10k",
}


def normalized(config):
    config = dict(config)
    config.setdefault("finetune_recon_loss_weight", 1.0)
    config.setdefault("finetune_update_bn_stats", True)
    for key in ("run_name", "resolved_run_dir", "resolved_v3_config"):
        config.pop(key, None)
    return config


def main():
    assert os.environ.get("SLURM_JOB_ID") and torch.cuda.is_available()
    torch.set_num_threads(4)
    print("AUDIT_START", os.environ["SLURM_JOB_ID"], flush=True)
    output = ROOT / "experiment_records/posthoc/20261031_open_codebook_acceptance"
    output.mkdir(parents=True, exist_ok=True)
    configs = {alias: yaml.safe_load((ROOT / "runs" / run / "config.yaml").read_text())
               for alias, run in RUNS.items()}
    summaries = {alias: read_json(ROOT / "runs" / run / "adaptation_summary.json")
                 for alias, run in RUNS.items()}
    reference = ROOT / "runs" / RUNS["frozen_noadd"]
    baseline = summaries["frozen_noadd"]["baseline"]
    for alias, run in RUNS.items():
        for name in ("training_data_manifest.json", "validation_triplets.json", "v3_effective_config.yaml"):
            assert (ROOT / "runs" / run / name).read_bytes() == (reference / name).read_bytes(), (alias, name)
        initial = {k: v for k, v in summaries[alias]["baseline"].items()
                   if k not in ("ood_addition", "combined_val_objective")}
        assert initial == baseline
    for suffix in ("noadd", "plus"):
        a, b = (normalized(configs[f"{policy}_{suffix}"]) for policy in ("frozen", "open"))
        assert {k for k in a.keys() | b.keys() if a.get(k) != b.get(k)} == {"ood_update_codebook"}
    teacher_path = Path(configs["open_plus"]["source_plus_checkpoint"])
    teacher_state = torch.load(teacher_path, map_location="cpu", weights_only=False)["addition_model"]
    source_path = ROOT / configs["open_plus"]["v3_checkpoint"]
    source_sha = sha256(source_path)
    source = torch.load(source_path, map_location="cpu", weights_only=False)["model"]
    source_atoms = source["vq._codebook.embed"].double().squeeze(0)
    results, table = {}, []
    for alias, run in RUNS.items():
        print("CHECK_ARTIFACTS", alias, flush=True)
        directory = ROOT / "runs" / run
        config = configs[alias]
        opened = config["ood_update_codebook"]
        assert config["resolved_v3_checkpoint_sha256"] == source_sha
        summary = summaries[alias]
        rows = [json.loads(line) for line in (directory / "metrics.jsonl").read_text().splitlines()]
        assert [r["step"] for r in rows] == [0, 1, *range(250, 10001, 250)]
        assert min(rows[1:], key=lambda r: r["val_objective"])["step"] == summary["best_step"] == 500
        assert "Completed 10000 steps" in (directory / "train.log").read_text()
        for row in rows:
            assert math.isfinite(row["val_objective"]) and row["vq_grad_norm"] == 0
            if not opened:
                assert row["codebook_max_abs_drift"] == 0
            if alias.endswith("plus"):
                assert row["plus_max_abs_drift"] == row["plus_grad_norm"] == 0
            if row["step"]:
                parts = [row[f"optim_weighted_{name}_loss"] for name in
                         ("recon", "content", "style", "sample", "fragment", "commit")]
                parts.append(row.get("optim_weighted_arithmetic_loss", 0))
                assert all(math.isfinite(v) for v in parts)
                assert math.isclose(sum(parts), row["optim_loss"], abs_tol=1e-6, rel_tol=1e-5)
                assert row["optim_image_count"] == 510
        result = {"run": run, "states": {}, "min_active_codes": min(r["val_active_codes"] for r in rows),
                  "unhealthy_mlccr_steps": [r["step"] for r in rows if r["mlccr_16"] < 1],
                  "changed_majority_steps": [r["step"] for r in rows if r["source_mapping_majority_agreement"] < 1]}
        with TemporaryDirectory(prefix="h24_readonly_") as scratch:
            print("LOAD_MODEL", alias, flush=True)
            v3, _ = build_finetune_model(resolve_finetune_config(config), Path(scratch), torch.device("cuda"))
            probe_config = {**config, "source_plus_checkpoint": str(teacher_path),
                            "plus_loss_weight": .0049, "target_grad_weight": 1.0}
            teacher = build_finetune_teacher(v3, probe_config)
            initial_teacher = _state_snapshot(teacher)
            fixed = mapping_to_int_labels(read_json(directory / "source_code_to_letter_mapping_initial.json"))
            loader = make_random_style_finetune_loader(config, ROOT / config["ood_val_dir"], training=False)
            for state in ("best", "final"):
                print("PROBE", alias, state, flush=True)
                payload = summary[state]
                for domain in ("ood_test", "seen_test", "ood_val", "source_val"):
                    assert page_paths(payload[domain]) == page_paths(baseline[domain])
                assert payload["ood_test"]["all_total"] == 32768 and payload["seen_test"]["all_total"] == 160000
                path = directory / ("best_1.pt" if state == "best" else "latest.pt")
                checkpoint = torch.load(path, map_location="cpu", weights_only=False)
                assert checkpoint["step"] == payload["step"]
                weights = checkpoint["v3_model"]
                changed_vq = [key for key in source if key.startswith("vq.") and not torch.equal(source[key], weights[key])]
                assert bool(changed_vq) == opened
                assert all(key.startswith("vq._codebook.") for key in changed_vq)
                if alias.endswith("plus"):
                    assert all(torch.equal(value, checkpoint["addition_model"][key]) for key, value in teacher_state.items())
                else:
                    assert "addition_model" not in checkpoint
                atoms = weights["vq._codebook.embed"].double().squeeze(0)
                atom_distances = (atoms - source_atoms).norm(dim=-1)
                relative_drift = float((atoms-source_atoms).norm() / source_atoms.norm())
                health = next(r for r in rows if r["step"] == payload["step"])
                if opened:
                    assert math.isclose(float(atom_distances.mean()), health["codebook_atom_mean_l2_drift"])
                v3.model.load_state_dict(weights, strict=True)
                del checkpoint, weights
                v3.eval()
                before = _state_snapshot(v3.model)
                mapping = estimate_adaptation_source_mapping(v3, config)
                saved_mapping = read_json(directory / f"source_code_to_letter_mapping_step_{payload['step']}.json")
                assert mapping["counts"] == saved_mapping["counts"]
                consistency = majority_label_code_consistency_from_mapping(mapping, label_counts=(16,))
                assert consistency["mlccr_16"] == health["mlccr_16"]
                measured = evaluate_frozen_operator(v3, teacher, loader, probe_config, mapping, fixed)
                if "ood_addition" in payload:
                    for key, value in payload["ood_addition"].items():
                        assert math.isclose(value, measured[key], rel_tol=1e-6, abs_tol=1e-9), key
                code_map = {int(k): int(v) for k, v in mapping["label_to_code"].items()}
                reverse = mapping_to_int_labels(mapping)
                triples = torch.tensor(enumerate_int_triplets(0, 15), device=v3.device)
                code_indices = torch.tensor([[code_map[int(n)] for n in row] for row in triples.cpu().tolist()], device=v3.device)
                with torch.no_grad():
                    codes = v3.model.vq.codebook[code_indices]
                    _, _, predicted, _ = teacher.plus_content(v3, codes[:, 0], codes[:, 1], freeze_codebook=True)
                failures = [{"triple": row, "target_code": int(ids[2]), "predicted_code": int(pred),
                             "predicted_label": reverse.get(int(pred))}
                            for row, ids, pred in zip(triples.tolist(), code_indices.tolist(), predicted.tolist())
                            if int(pred) != int(ids[2])]
                assert 136 - len(failures) == measured["label_majority_code_correct_count"]
                assert _max_state_drift(v3.model, before) == _max_state_drift(teacher, initial_teacher) == 0
                assert all(p.grad is None for p in v3.model.parameters())
                assert all(p.grad is None for p in teacher.parameters())
                unhealthy = [n for n in range(16) if reverse.get(code_map.get(n)) != n]
                confusion = payload["ood_test"]["confusion"]
                errors = sorted([(i, j, count) for i, row in enumerate(confusion)
                                 for j, count in enumerate(row) if i != j and count], key=lambda t: -t[2])
                row = {"arm": alias, "state": state, "step": payload["step"],
                       "ood": payload["ood_test"]["all_accuracy"], "old": payload["seen_test"]["all_accuracy"],
                       "ood_recon": payload["ood_full_page_v3_loss"]["v3_recon_loss"],
                       "old_recon": payload["source_val_v3_loss"]["v3_recon_loss"],
                       "mlccr16": consistency["mlccr_16"], "atom_mean_l2": float(atom_distances.mean()),
                       "relative_atom_drift": relative_drift,
                       "addition_number": measured["addition_number_accuracy"],
                       "addition_exact": measured["addition_exact_code_accuracy"],
                       "lmca": measured["label_majority_code_accuracy"]}
                detail = {**row, "posthoc_addition": measured, "lmca_failures": failures,
                          "unhealthy_labels": unhealthy, "changed_vq_keys": changed_vq,
                          "source_label_to_code": mapping["label_to_code"], "source_code_to_label": mapping["code_to_label"],
                          "source_assignment": payload["source_assignment_agreement"],
                          "largest_ood_error_cells": errors[:16], "ood_per_style": payload["ood_test"]["per_style"]}
                for domain in ("ood", "source"):
                    visual = read_json(directory / "vis" / f"{domain}_visuals_{state}_step_{payload['step']:08d}.json")
                    detail[domain + "_visual"] = {"page_paths": visual["page_paths"],
                        "mse": visual["reconstruction"]["mean_mse"], "chroma_rmse": visual["foreground_color"]["foreground_chroma_rmse"]}
                result["states"][state] = detail
                table.append(row)
                print(json.dumps(row), flush=True)
                print("ERRORS", alias, state, "unhealthy_labels", unhealthy, "LMCA", failures, flush=True)
                del before
            del v3, teacher, initial_teacher
            torch.cuda.empty_cache()
        results[alias] = result
    comparisons = {}
    for left, right in (("frozen_noadd", "open_noadd"), ("frozen_plus", "open_plus"),
                        ("open_noadd", "open_plus"), ("frozen_noadd", "frozen_plus")):
        comparisons[f"{left}_to_{right}"] = {}
        for state in ("best", "final"):
            a, b = summaries[left][state], summaries[right][state]
            comparisons[f"{left}_to_{right}"][state] = {
                "ood": paired_page_bootstrap(a["ood_test"], b["ood_test"]),
                "old_delta_pp": 100 * (b["seen_test"]["all_accuracy"] - a["seen_test"]["all_accuracy"])}
    audit = {"job_id": os.environ["SLURM_JOB_ID"], "source_sha256": source_sha,
             "teacher_sha256": sha256(teacher_path), "protocol": "matched artifacts and read-only current-map GPU operator probes",
             "scheduler_note": "Training accounting unavailable (slurmdbd refused connection); completion verified from artifacts/logs",
             "runs": results, "comparisons": comparisons}
    (output / "audit.json").write_text(json.dumps(audit, indent=2, allow_nan=False) + "\n")
    with (output / "comparison.csv").open("w", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=list(table[0]))
        writer.writeheader()
        writer.writerows(table)
    print("OPEN_CODEBOOK_ACCEPTANCE_PASS", output, flush=True)


if __name__ == "__main__":
    main()
