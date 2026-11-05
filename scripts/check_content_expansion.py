"""GPU preflight: real four-arm training, exact initialization, data and gradient audit."""
import json
import os
from pathlib import Path

import numpy as np
import torch

from src.adapt import sha256_file
from src.finetune_content import train
from src.v3_wrapper import load_yaml, save_json


ROOT = Path(__file__).resolve().parents[1]


def main():
    assert os.environ.get("SLURM_JOB_ID") and torch.cuda.is_available()
    torch.set_num_threads(4)
    output = ROOT / "experiment_records/posthoc/20261031_new_content_preflight"
    output.mkdir(parents=True, exist_ok=True)
    configs = [load_yaml(ROOT / "configs" / f"hex_rank2_newcontent_k22_replay{r}_v3loss{s}_s0_10k.yaml")
               for r in (0, 1) for s in (0, 1)]
    initial = torch.load(ROOT / configs[0]["expanded_checkpoint"], map_location="cpu", weights_only=False)
    source = torch.load(initial["source_checkpoint"], map_location="cpu", weights_only=False)["model"]
    for key, tensor in source.items():
        value = initial["model"][key]
        assert torch.equal(tensor, value if tensor.shape == value.shape else value[:, :16]), key
    manifests = json.loads((ROOT / configs[0]["new_data_root"] / "manifest.json").read_text())
    assert len(manifests["entries"]) == 4608 and manifests["renderer_version"] == 2
    assert len({e["sha256"] for e in manifests["entries"]}) == 4608
    for entry in manifests["entries"]:
        path = ROOT / configs[0]["new_data_root"] / entry["path"]
        assert sha256_file(path) == entry["sha256"]
    checks = []
    baselines = []
    for config in configs:
        config.update(run_name="smoke_" + config["run_name"] + "_" + os.environ["SLURM_JOB_ID"],
                      max_steps=5, eval_interval=5, visual_interval=5, mapping_pages_per_style=2,
                      val_pages_per_style=2, test_pages_per_style=2, num_workers=0)
        # Formal batch sizes are retained, so this also checks actual GPU memory.
        train(config)
        run = ROOT / "runs" / config["run_name"]
        rows = [json.loads(x) for x in (run / "metrics.jsonl").read_text().splitlines()]
        assert [r["step"] for r in rows] == [0, 1, 5]
        for row in rows[1:]:
            assert row["encoder_grad_norm"] > 0 and row["decoder_grad_norm"] > 0
            assert row["vq_grad_norm"] == 0
            assert np.isclose(row["optim_new_total_loss"] + row["optim_weighted_old_loss"], row["optim_loss"])
            for domain in ("new", "old"):
                expected = row[f"optim_{domain}_recon_loss"] + .1 * row[f"optim_{domain}_commit_loss"]
                expected += config["finetune_structure_loss_weight"] * row[f"optim_{domain}_v3_loss"]
                assert np.isclose(expected, row[f"optim_{domain}_total_loss"], rtol=1e-5, atol=1e-6)
        checkpoint = torch.load(run / "latest.pt", map_location="cpu", weights_only=False)
        assert checkpoint["v3_model"]["vq._codebook.embed"].shape == (1, 22, 512)
        assert not torch.equal(checkpoint["v3_model"]["vq._codebook.embed"], initial["model"]["vq._codebook.embed"])
        baseline = json.loads((run / "baseline.json").read_text())
        baselines.append((baseline["mapping"], baseline["new"]["accuracy"], baseline["old"]["accuracy"]))
        checks.append(dict(run=config["run_name"], last=rows[-1]))
        print("ARM_PASS", config["run_name"], flush=True)
    assert all(item == baselines[0] for item in baselines)
    save_json({"job_id": os.environ["SLURM_JOB_ID"], "checks": checks,
               "initial_prefix_exact": True, "matched_baselines": True}, output / "checks.json")
    print("NEW_CONTENT_PREFLIGHT_PASS", output, flush=True)


if __name__ == "__main__":
    main()
