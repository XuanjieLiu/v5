"""Read saved HEX results/configs/checkpoints; run only in a SLURM allocation.

No model forward, optimization, BN recalibration, or checkpoint selection.
"""
from __future__ import annotations

import csv
import json
import math
import os
from pathlib import Path

import torch
import yaml


ROOT = Path(__file__).resolve().parents[1]
RUNS = {
    "CR_replay_recon1": "20261010-1014__hex_rank2_codeRecon_adapt_v3w30_addw001_tgw1_recon1_s0_10k",
    "CR_replay_recon3": "20261017-1455__hex_rank2_codeRecon_adapt_v3w30_addw001_tgw1_recon3_s0_20k",
    "CR_replay_recon3_fastdecoder": "20261017-1455__hex_rank2_codeRecon_adapt_v3w30_addw001_tgw1_recon3_declr1e5_s0_20k",
    "CR_no_replay": "20261019-0754__hex_rank2_codeRecon_adapt_noreplay_addw001_tgw1_recon3_s0_20k",
    "FT_page_mean": "20261021-0813__hex_rank2_v3only_ood_mean_s0_10k",
    "FT_page_fragment": "20261021-0813__hex_rank2_v3only_ood_fragment_s0_10k",
    "FT_same_structure1": "20261021-1009__hex_rank2_v3only_ood_triplet_struct1_bs170_s0_10k",
    "FT_same_structure0": "20261021-1009__hex_rank2_v3only_ood_triplet_struct0_bs170_s0_10k",
    "FT_random_structure0": "20261021-1730__hex_rank2_v3only_ood_randomtriplet_struct0_bs170_s0_10k",
}


def read_json(path):
    return json.loads(path.read_text())


def compact_recognition(payload):
    return {key: payload.get(key) for key in (
        "all_accuracy", "fixed_all_accuracy", "all_correct", "all_total",
        "active_codes", "usage_perplexity", "oracle_one_to_one_accuracy")}


def checkpoint_audit(path, initial):
    checkpoint = torch.load(path, map_location="cpu", weights_only=False)
    state = checkpoint["v3_model"]
    vq_keys = [key for key in initial if key.startswith("vq.")]
    assert vq_keys
    result = {"step": checkpoint["step"], "vq_tensor_count": len(vq_keys),
              "vq_exactly_initial": all(torch.equal(initial[key], state[key]) for key in vq_keys)}
    assert result["vq_exactly_initial"], path
    for component in ("encoder", "decoder"):
        prefix = component + "."
        keys = [key for key in initial if key.startswith(prefix) and
                key.endswith(("running_mean", "running_var", "num_batches_tracked"))]
        assert keys, component
        counts = [(state[key] - initial[key]).item() for key in keys if key.endswith("num_batches_tracked")]
        moments = [float((state[key].double() - initial[key].double()).abs().max())
                   for key in keys if not key.endswith("num_batches_tracked")]
        result[component + "_bn"] = {
            "buffer_count": len(keys), "changed_buffers": sum(not torch.equal(initial[k], state[k]) for k in keys),
            "forward_count_delta_min": min(counts), "forward_count_delta_max": max(counts),
            "moment_max_abs_drift": max(moments)}
    if checkpoint["config"]["adaptation_mode"] == "v3_only_ood":
        assert "addition_model" not in checkpoint
    return result


def main():
    if not os.environ.get("SLURM_JOB_ID"):
        raise RuntimeError("Run this checkpoint audit inside SLURM, never on the login node")
    torch.set_num_threads(1)
    output = ROOT / "experiment_records/posthoc/20261022_finetune_comparison"
    output.mkdir(parents=True, exist_ok=True)
    first = yaml.safe_load((ROOT / "runs" / next(iter(RUNS.values())) / "config.yaml").read_text())
    source = torch.load(ROOT / first["v3_checkpoint"], map_location="cpu", weights_only=False)["model"]
    results, table = {}, []
    for alias, run in RUNS.items():
        directory = ROOT / "runs" / run
        config = yaml.safe_load((directory / "config.yaml").read_text())
        assert config["resolved_v3_checkpoint_sha256"] == first["resolved_v3_checkpoint_sha256"]
        summary = read_json(directory / "adaptation_summary.json")
        best = read_json(directory / "best_1_evaluation.json")
        rows = [json.loads(line) for line in (directory / "metrics.jsonl").read_text().splitlines()]
        expected = [0, 1, *range(config["eval_interval"], config["max_steps"] + 1, config["eval_interval"])]
        # Historical adapt.py records baseline in baseline.json, not metrics.
        if rows[0]["step"] != 0:
            expected.remove(0)
        assert [row["step"] for row in rows] == expected, run
        assert all(math.isfinite(row["val_objective"]) for row in rows)
        assert all(row.get("optim_loss") is None or math.isfinite(row["optim_loss"]) for row in rows)
        assert all(row["codebook_max_abs_drift"] == 0 for row in rows)
        ft = config["adaptation_mode"] == "v3_only_ood"
        if ft:
            for row in rows[1:]:
                components = [row[f"optim_weighted_{name}_loss"] for name in
                              ("recon", "content", "style", "sample", "fragment", "commit")]
                assert math.isclose(sum(components), row["optim_loss"], abs_tol=1e-6, rel_tol=1e-5)
                expected_images = config["batch_size"] * (16 if config.get("finetune_input_mode", "page") == "page" else 3)
                assert row.get("optim_image_count", expected_images) == expected_images
        else:
            assert all(row["plus_max_abs_drift"] == row["plus_grad_norm"] == 0 for row in rows)
        model_config = yaml.safe_load((ROOT / config["resolved_v3_config"]).read_text())
        result = {
            "run": run, "config": config, "effective_model_config": model_config,
            "metric_row_count": len(rows), "states": {}, "selected_step": best["step"],
            "logged_loss_samples": [row for row in rows if row["step"] in (1, 1000, 10000, 20000)],
        }
        for state_name, payload in (("initial", summary["baseline"]), ("best", best), ("final", summary["final"])):
            state = {name: compact_recognition(payload[name]) for name in ("ood_test", "seen_test")}
            step = 0 if state_name == "initial" else best["step"] if state_name == "best" else config["max_steps"]
            state["step"] = step
            for domain in ("ood", "source"):
                tag = "baseline" if step == 0 else f"best_step_{step:08d}" if state_name == "best" else f"final_step_{step:08d}"
                path = directory / "vis" / f"{domain}_visuals_{tag}.json"
                if not path.exists() and state_name == "final":
                    path = directory / "vis" / f"{domain}_visuals_step_{step:08d}.json"
                if path.exists():
                    visual = read_json(path)
                    state[domain + "_visual_sample"] = {
                        "page_paths": visual["page_paths"], "mse": visual["reconstruction"]["mean_mse"],
                        "chroma_rmse": visual.get("foreground_color", {}).get("foreground_chroma_rmse")}
            if state_name != "initial":
                state["checkpoint_audit"] = checkpoint_audit(directory / ("best_1.pt" if state_name == "best" else "latest.pt"), source)
                assert state["checkpoint_audit"]["step"] == step
            result["states"][state_name] = state
        results[alias] = result
        item = {"arm": alias, "run": run, "best_step": best["step"], "max_steps": config["max_steps"],
                "encoder_lr": config["v3_adaptation_learning_rate"],
                "decoder_lr": config.get("decoder_adaptation_learning_rate", config["v3_adaptation_learning_rate"]),
                "replay": config["source_replay_enabled"],
                "style_mode": model_config["model_config"].get("decoder_style_mode", "fragment")}
        for state_name in ("best", "final"):
            state = result["states"][state_name]
            for domain, payload_key in (("ood", "ood_test"), ("source", "seen_test")):
                item[f"{state_name}_{domain}_accuracy"] = state[payload_key]["all_accuracy"]
                item[f"{state_name}_{domain}_visual_chroma"] = state.get(domain + "_visual_sample", {}).get("chroma_rmse")
        table.append(item)
        print(json.dumps(item), flush=True)
    visual_paths = [r["states"]["best"]["ood_visual_sample"]["page_paths"] for r in results.values()
                    if "ood_visual_sample" in r["states"]["best"]]
    assert all(paths == visual_paths[0] for paths in visual_paths)
    payload = {"job_id": os.environ["SLURM_JOB_ID"], "protocol": "saved artifacts only; no model execution",
               "source_sha256": first["resolved_v3_checkpoint_sha256"],
               "ood_visual_sample_paths_identical": True, "runs": results}
    (output / "audit.json").write_text(json.dumps(payload, indent=2, allow_nan=False) + "\n")
    with (output / "comparison.csv").open("w") as stream:
        writer = csv.DictWriter(stream, fieldnames=list(table[0]))
        writer.writeheader()
        writer.writerows(table)
    print("AUDIT_PASS", output, flush=True)


if __name__ == "__main__":
    main()
