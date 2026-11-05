"""SLURM-only, no-update re-evaluation of completed K32 replay checkpoints."""
import csv
import argparse
import json
import os
from pathlib import Path
from tempfile import TemporaryDirectory

import numpy as np
import torch

from src.adapt import _state_snapshot, _max_state_drift, sha256_file
from src.content_expansion_eval import collect, maps_from_counts, score, joint_health
from src.pipelines.content_expansion import SYMBOLS, build_model, page_loader
from src.train import build_v3_loss, resolve_path
from src.v3_wrapper import load_yaml, save_json


ROOT = Path(__file__).resolve().parents[1]
OUTPUT = ROOT / "experiment_records/posthoc/20261101_ssce_k32_acceptance"


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--replay", type=int, choices=(0, 1), default=1)
    parser.add_argument("--allcontent-ood", action="store_true")
    args = parser.parse_args()
    if args.allcontent_ood and not args.replay:
        parser.error("All-content OOD acceptance requires replay1")
    assert os.environ.get("SLURM_JOB_ID") and torch.cuda.is_available()
    torch.set_num_threads(4)
    output = OUTPUT if args.replay else ROOT / "experiment_records/posthoc/20261101_ssce_k32_replay0_acceptance"
    if args.allcontent_ood:
        output = ROOT / "experiment_records/posthoc/20261101_ssce_k32_allcontent_ood_acceptance"
    output.mkdir(parents=True, exist_ok=True)
    results, table = {}, []
    shared_baseline = None
    for weight in (0, 1):
        name = (f"20261101-1634__hex_rank2_newcontent_k32_mixed_replay1_v3loss{weight}_s0_10k"
                if args.replay else f"20261101-1838__hex_rank2_newcontent_k32_replay0_v3loss{weight}_s0_10k")
        if args.allcontent_ood:
            name = f"20261101-2151__hex_rank2_allcontent_ood_k32_mixed_replay1_v3loss{weight}_s0_10k"
        run = ROOT / "runs" / name
        config = load_yaml(run / "config.yaml")
        summary = json.loads((run / "adaptation_summary.json").read_text())
        rows = [json.loads(x) for x in (run / "metrics.jsonl").read_text().splitlines()]
        assert [r["step"] for r in rows] == [0, 1, *range(250, 10001, 250)]
        assert "Completed 10000 steps" in (run / "train.log").read_text()
        assert sha256_file(resolve_path(config["expanded_checkpoint"])) == config["expanded_checkpoint_sha256"]
        if args.allcontent_ood:
            from generate_hex_datasets import OOD_STYLES, S_LIST
            preflight = json.loads((ROOT / "experiment_records/posthoc/20261101_ssce_k32_allcontent_ood_preflight/dataset_audit.json").read_text())
            for domain in ("old", "new"):
                manifest = resolve_path(config[f"{domain}_data_root"]) / "manifest.json"
                assert sha256_file(manifest) == preflight[domain]["manifest_sha256"]
                metadata = json.loads(manifest.read_text())
                assert set(metadata["styles"]) == set(OOD_STYLES)
                assert set(metadata["styles"]).isdisjoint(S_LIST)
                assert metadata["pages_per_style"] == dict(train=256, val=64, test=256)
        for row in rows:
            assert row["joint_oracle_one_to_one"] is None
            if row["step"]:
                assert row["encoder_grad_norm"] > 0 and row["decoder_grad_norm"] > 0 and row["vq_grad_norm"] == 0
                assert np.isclose(row["optim_loss"], row["optim_new_total_loss"] + row["optim_weighted_old_loss"])
                assert row["optim_image_count"] == 384 * (1 + args.replay)
                if not args.replay:
                    assert row["optim_old_total_loss"] == row["optim_weighted_old_loss"] == 0
        selected = min(rows[1:], key=lambda r: r["val_objective"])
        assert selected["step"] == summary["best_step"]
        for step in range(1000, 10001, 1000):
            for prefix in ("joint_code_match", "joint_code_usage", "joint_reconstruction", "codebook_reconstruction"):
                assert (run / "vis" / f"{prefix}_step_{step:08d}.png").exists()
        reset_path = run / "ema_replacements.jsonl"
        resets = [json.loads(x) for x in reset_path.read_text().splitlines()] if reset_path.exists() else []
        assert sum(len(event["codes"]) for event in resets) == rows[-1]["ema_replacements_since_start"]
        assert sum(code < 16 for event in resets for code in event["codes"]) == rows[-1]["ema_old_slot_replacements_since_start"]
        details = {"run": run.name, "metric_rows": len(rows), "states": {},
                   "ema_replacements": rows[-1]["ema_replacements_since_start"],
                   "old_slot_replacements": rows[-1]["ema_old_slot_replacements_since_start"],
                   "last_nonzero_logged_v3_loss": {d: max([0] + [r["step"] for r in rows[1:] if r[f"optim_{d}_v3_loss"] != 0]) for d in ("new", "old")}}
        if not args.replay:
            reference_dir = ROOT / f"runs/20261101-1634__hex_rank2_newcontent_k32_mixed_replay1_v3loss{weight}_s0_10k"
            reference = json.loads((reference_dir / "adaptation_summary.json").read_text())
            ref_config = load_yaml(reference_dir / "config.yaml")
            assert {key for key in config if config[key] != ref_config.get(key)} == {"run_name", "source_replay_enabled"}
            assert summary["baseline"]["mapping"] == reference["baseline"]["mapping"]
            for key in ("joint", "joint_test"):
                assert summary["baseline"][key]["counts"] == reference["baseline"][key]["counts"]
            for key in ("new_test", "old_test"):
                assert summary["baseline"][key]["page_paths"] == reference["baseline"][key]["page_paths"]
            reference_rows = [json.loads(x) for x in (reference_dir / "metrics.jsonl").read_text().splitlines()]
            details["matched_replay1"] = {
                "run": reference_dir.name,
                "ema_replacements": reference_rows[-1]["ema_replacements_since_start"],
                "old_slot_replacements": reference_rows[-1]["ema_old_slot_replacements_since_start"],
                "final_recognition_delta_new": summary["final"]["new_test"]["accuracy"] - reference["final"]["new_test"]["accuracy"],
                "final_recognition_delta_old": summary["final"]["old_test"]["accuracy"] - reference["final"]["old_test"]["accuracy"],
                "final_joint_purity_delta": summary["final"]["joint_test"]["code_purity"] - reference["final"]["joint_test"]["code_purity"],
            }
        with TemporaryDirectory(prefix="ssce_k32_audit_") as temp:
            v3, _ = build_model(config, Path(temp), torch.device("cuda"))
            loss_fn = build_v3_loss(v3, include_rank=False)
            loaders = {split: {d: page_loader(config, d, split, pages_per_style=config[key]) for d in ("old", "new")}
                       for split, key in (("train", "mapping_pages_per_style"), ("val", "val_pages_per_style"), ("test", "test_pages_per_style"))}
            initial_assignments = None
            for state, path in (("baseline", resolve_path(config["expanded_checkpoint"])),
                                ("best", run / "best_1.pt"), ("final", run / "latest.pt")):
                payload = summary[state]
                checkpoint = torch.load(path, map_location="cpu", weights_only=False)
                v3.model.load_state_dict(checkpoint["model" if state == "baseline" else "v3_model"], strict=True)
                if state != "baseline":
                    assert checkpoint["step"] == payload["step"]
                del checkpoint
                v3.eval()
                snapshot = _state_snapshot(v3.model)
                calibration = {d: collect(v3, loss_fn, loaders["train"][d], 16 if d == "new" else 0) for d in ("old", "new")}
                mapping = maps_from_counts(np.asarray(calibration["old"]["counts"]) + calibration["new"]["counts"])
                assert mapping == payload["mapping"] and mapping["hungarian"] is None
                measured = {}
                for split in ("val", "test"):
                    observed = {d: collect(v3, loss_fn, loaders[split][d], 16 if d == "new" else 0) for d in ("old", "new")}
                    joint = joint_health(observed["old"], observed["new"], mapping)
                    saved_joint = payload["joint" if split == "val" else "joint_test"]
                    assert joint["counts"] == saved_joint["counts"]
                    assert np.asarray(joint["counts"]).shape == (22, 32)
                    support = 128 if split == "val" else 2048
                    assert (np.asarray(joint["counts"]).sum(1) == support).all()
                    for d in ("old", "new"):
                        saved = payload[d if split == "val" else f"{d}_test"]
                        assert observed[d]["page_paths"] == saved["page_paths"]
                        assert set(observed[d]["page_paths"]).isdisjoint(calibration[d]["page_paths"])
                        current = score(observed[d], mapping, summary["baseline"]["mapping"]["code_to_label"])
                        for key in ("accuracy", "code_purity", "hungarian_accuracy", "oracle_one_to_one"):
                            assert current[key] == saved[key]
                        assert np.isclose(observed[d]["losses"]["recon_loss"], saved["losses"]["recon_loss"], rtol=1e-5)
                        measured[f"{split}_{d}"] = observed[d]
                counts = np.asarray(payload["joint_test"]["counts"])
                if state == "baseline":
                    initial_assignments = np.asarray(measured["test_old"]["assignments"])
                    if shared_baseline is None:
                        shared_baseline = counts
                    else:
                        assert np.array_equal(shared_baseline, counts)
                agreement = float((np.asarray(measured["test_old"]["assignments"]) == initial_assignments).mean())
                values = dict(v3_weight=weight, state=state, step=payload["step"],
                              new_recognition=payload["new_test"]["accuracy"], old_recognition=payload["old_test"]["accuracy"],
                              new_purity=payload["new_test"]["code_purity"], old_purity=payload["old_test"]["code_purity"],
                              joint_purity=payload["joint_test"]["code_purity"], joint_recognition=payload["joint_test"]["majority_recognition"],
                              active_codes=payload["joint_test"]["active_codes"],
                              new_recon=payload["new"]["losses"]["recon_loss"], old_recon=payload["old"]["losses"]["recon_loss"],
                              old_fixed_accuracy=payload["old_test"]["fixed_old_accuracy"], old_assignment_agreement=agreement,
                              preserved_old_slot_labels=sum(mapping["code_to_label"][k] == summary["baseline"]["mapping"]["code_to_label"][k] for k in range(16)))
                table.append(values)
                new_confusion = np.asarray(payload["new_test"]["confusion"])
                old_confusion = np.asarray(payload["old_test"]["confusion"])
                conflict_codes = np.flatnonzero((counts[:16].sum(0) > 0) & (counts[16:].sum(0) > 0))
                # Recalibrating on NEW TRAIN only is a diagnostic, not a new
                # official mapping that would hide conflicts with old glyphs.
                new_cal_counts = np.asarray(calibration["new"]["counts"])
                new_only_mapping = np.where(new_cal_counts.sum(0) > 0, new_cal_counts.argmax(0), -1)
                new_test_counts = np.asarray(measured["test_new"]["counts"])
                new_only_recognition = float(sum(new_test_counts[label, code] for code, label in enumerate(new_only_mapping)
                                                 if label >= 0) / new_test_counts.sum())
                details["states"][state] = {**values,
                    "codes_per_glyph": {s: np.flatnonzero(counts[i]).tolist() for i, s in enumerate(SYMBOLS)},
                    "per_style_new_accuracy": payload["new_test"]["per_style_accuracy"],
                    "per_style_old_accuracy": payload["old_test"]["per_style_accuracy"],
                    "per_label_errors": {symbol: int((new_confusion if label >= 16 else old_confusion)[label].sum()
                                                       - (new_confusion if label >= 16 else old_confusion)[label, label])
                                         for label, symbol in enumerate(SYMBOLS)},
                    "per_style_errors": {
                        domain: {style: int(np.asarray(matrix).sum() - sum(
                            np.asarray(matrix)[label, code] for code, label in enumerate(mapping["code_to_label"]) if label >= 0))
                                 for style, matrix in measured[f"test_{domain}"]["per_style_counts"].items()}
                        for domain in ("old", "new")},
                    "mlccr_all": mapping["mlccr_all"], "eval_model_state_drift": 0,
                    "new_only_calibration_recognition": new_only_recognition,
                    "new_errors_mapped_to_old": int(new_confusion[16:, :16].sum()),
                    "new_errors_unmapped": int(new_confusion[16:, -1].sum()),
                    "new_errors_mapped_to_other_new": int(new_confusion[16:, 16:22].sum() - np.trace(new_confusion[16:, 16:22])),
                    "old_errors_mapped_to_new": int(old_confusion[:16, 16:22].sum()),
                    "old_errors_between_old": int(old_confusion[:16, :16].sum() - np.trace(old_confusion[:16, :16])),
                    "new_error_targets": {SYMBOLS[k]: int(new_confusion[16:, k].sum()) for k in range(16) if new_confusion[16:, k].sum()},
                    "cross_domain_shared_codes": conflict_codes.tolist(),
                    "cross_domain_shared_code_counts": {str(k): {s: int(counts[y, k]) for y, s in enumerate(SYMBOLS) if counts[y, k]} for k in conflict_codes}}
                assert _max_state_drift(v3.model, snapshot) == 0
                assert all(p.grad is None for p in v3.model.parameters())
                print("K32_AUDIT_STATE_PASS", json.dumps(values), flush=True)
                del snapshot
            del v3
        torch.cuda.empty_cache()
        results[f"V{weight}"] = details
        save_json({"job_id": os.environ["SLURM_JOB_ID"], "replay_enabled": bool(args.replay),
                   "allcontent_ood": args.allcontent_ood, "runs": results}, output / "audit.json")
    with (output / "comparison.csv").open("w", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=list(table[0]))
        writer.writeheader()
        writer.writerows(table)
    print("K32_ACCEPTANCE_PASS", flush=True)


if __name__ == "__main__":
    main()
