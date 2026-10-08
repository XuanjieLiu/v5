"""Compute-node integration smoke for both frozen-HEX codeRecon paths."""
from __future__ import annotations

import argparse
import json
import math
from pathlib import Path
from unittest.mock import patch

import torch

from src.train import train
from src.v3_wrapper import FrozenV3, load_yaml


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--stamp", required=True)
    args = parser.parse_args()
    assert torch.cuda.is_available(), "Smoke must run in a GPU allocation."
    for variant in ("repo", "repo_mean"):
        config = load_yaml(f"configs/hex_k16_{variant}_codeRecon_h2048x3_20k.yaml")
        config.update(
            run_name=f"smoke_{args.stamp}__hex_{variant}_codeRecon_visuals",
            max_steps=4, eval_interval=2, vis_interval=3,
            batch_size=8, num_workers=0, mapping_max_pages=8,
            eval_image_triplets_per_pair=1, vis_num_examples=2,
        )
        captured = {}

        def capture_v3(*a, **kw):
            model = FrozenV3(*a, **kw)
            captured["v3"] = model
            captured["state"] = {
                k: v.detach().cpu().clone() for k, v in model.model.state_dict().items()
            }
            return model

        with patch("src.train.FrozenV3", side_effect=capture_v3):
            run_dir = train(config)
        v3 = captured["v3"]
        assert not any(p.requires_grad or p.grad is not None for p in v3.model.parameters())
        for name, value in v3.model.state_dict().items():
            assert torch.equal(value.cpu(), captured["state"][name]), name
        rows = [json.loads(line) for line in (run_dir / "metrics.jsonl").read_text().splitlines()]
        for row in rows:
            for key in ("optim_loss", "optim_plus_loss", "optim_commit_loss"):
                assert math.isfinite(row[key]), (key, row[key])
            assert row["optim_plus_grad_norm"] > 0
            assert row["optim_v3_grad_norm"] == 0
        assert [row["step"] for row in rows] == [1, 2, 3, 4]
        vis = run_dir / "vis"
        assert not (vis / "triplet_grid_step_2.png").exists()
        assert (vis / "triplet_grid_step_3.png").exists()
        assert (vis / "eval_confusion_step_3.png").exists()
        best = torch.load(run_dir / "best_1.pt", map_location="cpu")
        assert best["config"]["prediction_mode"] == "content"
        assert (vis / f"triplet_grid_best_1_step_{best['step']}.png").exists()
        assert (vis / f"eval_confusion_best_1_step_{best['step']}.png").exists()
        mapping = json.loads((run_dir / "v3_codebook_mapping_best_1.json").read_text())
        grid = json.loads((vis / f"triplet_grid_best_1_step_{best['step']}.json").read_text())
        for row in grid["examples"]:
            assert row["mapped_number"] == mapping["code_to_label"].get(str(row["predicted_code"]))
        raw = torch.randn(8, v3.content_dim, device=v3.device, requires_grad=True)
        from src.plus_model import quantize_content_ste
        quantized, _, commit = quantize_content_ste(v3, raw)
        (quantized.square().mean() + 0.1 * commit).backward()
        assert raw.grad is not None and raw.grad.norm() > 0
        print(f"PASS {variant}: frozen V3 exact equality, finite MSE/commit, plus gradient, cadence, best mapping", flush=True)
        del captured, v3, best
        torch.cuda.empty_cache()


if __name__ == "__main__":
    main()
