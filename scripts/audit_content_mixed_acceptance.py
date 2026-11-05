"""Read-only SSCE mixed-forward acceptance and within-page style-swap probes."""
import csv
import json
import os
from pathlib import Path
from tempfile import TemporaryDirectory

import numpy as np
import torch
import torch.nn.functional as F

from src.adapt import _state_snapshot, _max_state_drift, sha256_file
from src.content_expansion_eval import collect, maps_from_counts, score, joint_health
from src.pipelines.content_expansion import SYMBOLS, build_model, page_loader
from src.train import build_v3_loss
from src.v3_wrapper import load_yaml, save_json
from audit_content_expansion import summarize, conditional_style_information


ROOT = Path(__file__).resolve().parents[1]
OUTPUT = ROOT / "experiment_records/posthoc/20261101_ssce_mixed_acceptance"


@torch.no_grad()
def style_probe(v3, loader):
    """Hold quantized content fixed; change only style within same-style pages."""
    v3.eval()
    losses = dict(own=0., page_mean=0., within_page_roll=0.)
    n = 0
    for batch in loader:
        images = batch["images"].to(v3.device)
        recon, _, codes, _, _, style = v3.model(images, freeze_codebook=True)
        outputs = dict(own=recon,
                       page_mean=v3.model.decode(codes, style.mean(1, keepdim=True).expand_as(style)),
                       within_page_roll=v3.model.decode(codes, style.roll(1, dims=1)))
        for key, output in outputs.items():
            losses[key] += float(F.mse_loss(output, images, reduction="sum"))
        n += images.numel()
    return {key: value / n for key, value in losses.items()}


def mapping_changes(payload, initial):
    counts = np.asarray(payload["joint_test"]["counts"])
    initial_counts = np.asarray(initial["joint_test"]["counts"])
    initial_codes = initial_counts[:16].argmax(1)
    # The expanded source assigns every old glyph to one deterministic atom.
    assert (np.count_nonzero(initial_counts[:16], axis=1) == 1).all()
    current_codes = counts.argmax(1)
    initial_names = initial["mapping"]["code_to_label"]
    current_names = payload["mapping"]["code_to_label"]
    by_glyph = []
    for label in range(16):
        by_glyph.append(dict(glyph=SYMBOLS[label], initial_code=int(initial_codes[label]),
                             current_test_majority_code=int(current_codes[label]),
                             initial_assignment_agreement=float(counts[label, initial_codes[label]] / counts[label].sum())))
    collisions = []
    for code in range(22):
        labels = np.flatnonzero(current_codes == code)
        if len(labels) > 1:
            collisions.append(dict(code=code, glyphs=[SYMBOLS[k] for k in labels]))
    return dict(old_assignment_agreement=float(sum(counts[y, initial_codes[y]] for y in range(16)) / counts[:16].sum()),
                unchanged_old_glyph_majority_code_count=int((initial_codes == current_codes[:16]).sum()),
                unchanged_original_slot_majority_label_count=sum(initial_names[k] == current_names[k] for k in range(16)),
                original_slot_labels_before=[SYMBOLS[k] if k >= 0 else "?" for k in initial_names[:16]],
                original_slot_labels_now=[SYMBOLS[k] if k >= 0 else "?" for k in current_names[:16]],
                old_glyphs=by_glyph, test_majority_code_collisions=collisions)


def main():
    assert os.environ.get("SLURM_JOB_ID") and torch.cuda.is_available()
    torch.set_num_threads(4)
    OUTPUT.mkdir(parents=True, exist_ok=True)
    report, table = {}, []
    for weight in (0, 1):
        run = ROOT / f"runs/20261101-1224__hex_rank2_newcontent_k22_mixed_replay1_v3loss{weight}_s0_cont40k"
        parent = ROOT / f"runs/20261031-1525__hex_rank2_newcontent_k22_replay1_v3loss{weight}_s0_10k"
        cfg = load_yaml(run / "config.yaml")
        summary = json.loads((run / "adaptation_summary.json").read_text())
        parent_summary = json.loads((parent / "adaptation_summary.json").read_text())
        continuation = json.loads((run / "continuation.json").read_text())
        assert sha256_file(parent / "latest.pt") == continuation["checkpoint_sha256"]
        rows = [json.loads(s) for s in (run / "metrics.jsonl").read_text().splitlines()]
        assert [r["step"] for r in rows] == [10000, 10001, *range(10250, 40001, 250)]
        assert "Completed 40000 steps" in (run / "train.log").read_text()
        for row in rows[1:]:
            assert row["encoder_grad_norm"] > 0 and row["decoder_grad_norm"] > 0 and row["vq_grad_norm"] == 0
            assert np.isclose(row["optim_loss"], row["optim_new_total_loss"] + row["optim_weighted_old_loss"])
        for step in range(11000, 40001, 1000):
            for prefix in ("joint_code_match", "joint_code_usage", "joint_reconstruction", "codebook_reconstruction"):
                assert (run / "vis" / f"{prefix}_step_{step:08d}.png").exists()
        result = dict(run=run.name, states={}, style_probes={},
                      metric_rows=len(rows), complete_periodic_visuals=True,
                      nonzero_logged_v3_loss={d: [r["step"] for r in rows[1:] if r[f"optim_{d}_v3_loss"] != 0]
                                             for d in ("new", "old")},
                      late_validation_windows=[])
        for start in (10000, 20000, 30000, 35000):
            group = [r for r in rows if start < r["step"] <= min(start + 5000, 40000)]
            result["late_validation_windows"].append(dict(start=start, end=min(start + 5000, 40000),
                **{k: {"min": min(r[k] for r in group), "max": max(r[k] for r in group),
                       "mean": float(np.mean([r[k] for r in group]))}
                   for k in ("val_objective", "joint_oracle_one_to_one", "old_accuracy", "optim_loss")}))
        with TemporaryDirectory(prefix="ssce_mixed_acceptance_") as temp:
            v3, _ = build_model(cfg, Path(temp), torch.device("cuda"))
            loss_fn = build_v3_loss(v3, include_rank=False)
            calibration = {d: page_loader(cfg, d, "train", pages_per_style=16) for d in ("new", "old")}
            validation = {d: page_loader(cfg, d, "val", pages_per_style=16) for d in ("new", "old")}
            states = [("initial", ROOT / cfg["expanded_checkpoint"], summary["baseline"]),
                      ("parent10k", parent / "latest.pt", parent_summary["final"]),
                      ("best", run / "best_1.pt", summary["best"]),
                      ("final", run / "latest.pt", summary["final"])]
            initial_assignments = None
            for state, path, payload in states:
                print("CHECK", weight, state, flush=True)
                checkpoint = torch.load(path, map_location="cpu", weights_only=False)
                if state != "initial":
                    assert checkpoint["step"] == payload["step"]
                v3.model.load_state_dict(checkpoint["model" if state == "initial" else "v3_model"], strict=True)
                del checkpoint
                v3.eval()
                snapshot = _state_snapshot(v3.model)
                calibrated = {d: collect(v3, loss_fn, calibration[d], 16 if d == "new" else 0) for d in calibration}
                mapping = maps_from_counts(np.asarray(calibrated["old"]["counts"]) + np.asarray(calibrated["new"]["counts"]))
                assert mapping == payload["mapping"]
                observed = {d: collect(v3, loss_fn, validation[d], 16 if d == "new" else 0) for d in validation}
                assert joint_health(observed["old"], observed["new"])["counts"] == payload["joint"]["counts"]
                for d in observed:
                    assert score(observed[d], mapping)["accuracy"] == payload[d]["accuracy"]
                if initial_assignments is None:
                    initial_assignments = observed["old"]["assignments"]
                assignments = float(np.equal(initial_assignments, observed["old"]["assignments"]).mean())
                identity = mapping_changes(payload, summary["baseline"])
                values = dict(v3_weight=weight, state=state, **summarize(payload),
                              old_fixed_accuracy=payload["old_test"]["fixed_old_accuracy"],
                              old_assignment_agreement=identity["old_assignment_agreement"],
                              preserved_old_slot_labels=identity["unchanged_original_slot_majority_label_count"])
                table.append(values)
                result["states"][state] = dict(**values, mapping_changes=identity,
                    val_old_assignment_agreement=assignments,
                    conditional_style_information_bits={d: conditional_style_information(observed[d]) for d in observed})
                result["style_probes"][state] = {d: style_probe(v3, validation[d]) for d in validation}
                assert _max_state_drift(v3.model, snapshot) == 0
                assert all(p.grad is None for p in v3.model.parameters())
                print(json.dumps(values), flush=True)
                print("STYLE_PROBE", weight, state, result["style_probes"][state], flush=True)
                del snapshot
            del v3
            torch.cuda.empty_cache()
        report[f"V{weight}"] = result
        save_json({"job_id": os.environ["SLURM_JOB_ID"], "runs": report}, OUTPUT / "audit.json")
    with (OUTPUT / "comparison.csv").open("w", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=list(table[0]))
        writer.writeheader()
        writer.writerows(table)
    print("MIXED_ACCEPTANCE_PASS", flush=True)


if __name__ == "__main__":
    main()
