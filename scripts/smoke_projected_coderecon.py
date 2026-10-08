"""GPU-only integration checks for projCodeRecon and checkpoint resume."""
import argparse
import json
import math
from unittest.mock import patch

import torch

from src.train import train
from src.data import iter_batches_forever
from src.v3_wrapper import FrozenV3, load_yaml


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--stamp", required=True)
    parser.add_argument("--config_suffix", default="")
    parser.add_argument("--batch_size", type=int, default=8)
    parser.add_argument("--num_workers", type=int, default=0)
    args = parser.parse_args()
    assert torch.cuda.is_available()
    for variant in ("repo", "repo_mean"):
        config = load_yaml(
            f"configs/hex_k16_{variant}_projCodeRecon_d8_h512x2_20k{args.config_suffix}.yaml"
        )
        config.update(run_name=f"smoke_{args.stamp}__{variant}_projCodeRecon",
                      max_steps=10, batch_size=args.batch_size,
                      num_workers=args.num_workers, eval_interval=5,
                      mapping_max_pages=8, eval_image_triplets_per_pair=1,
                      vis_interval=5, vis_num_examples=2)
        captured = {}
        batch_sizes = []

        def capture_batches(loader):
            for batch in iter_batches_forever(loader):
                size = int(batch["images"].size(0))
                batch_sizes.append(size)
                if config.get("train_triplet_drop_last", False):
                    assert size == config["batch_size"], batch_sizes
                yield batch

        def capture(*args, **kwargs):
            model = FrozenV3(*args, **kwargs)
            captured["v3"] = model
            captured["initial"] = {k: t.cpu().clone() for k, t in model.model.state_dict().items()}
            return model

        with patch("src.train.FrozenV3", side_effect=capture), patch(
            "src.train.iter_batches_forever", side_effect=capture_batches
        ):
            run_dir = train(config)
        assert len(batch_sizes) == 10, batch_sizes
        v3 = captured["v3"]
        assert not any(p.requires_grad or p.grad is not None for p in v3.model.parameters())
        assert all(torch.equal(t.cpu(), captured["initial"][k]) for k, t in v3.model.state_dict().items())
        checkpoint = torch.load(run_dir / "latest.pt", map_location="cpu")
        matrix = checkpoint["addition_model"]["projector.matrix"]
        assert matrix.shape == (512, 8)
        assert torch.equal(matrix, v3.random_codebook_projection.matrix.cpu())
        rows = [json.loads(line) for line in (run_dir / "metrics.jsonl").read_text().splitlines()]
        for row in rows:
            assert all(math.isfinite(row[k]) for k in ("optim_loss", "optim_plus_loss", "optim_commit_loss"))
            assert row["optim_plus_grad_norm"] > 0 and row["optim_v3_grad_norm"] == 0
            assert abs(row["optim_loss"] - row["optim_plus_loss"] - .1 * row["optim_commit_loss"]) < 1e-5
        best = json.loads((run_dir / "best_1_evaluation.json").read_text())
        tag = f"best_1_step_{best['step']}"
        assert (run_dir / "vis" / f"eval_confusion_{tag}.png").is_file()
        assert (run_dir / "vis" / f"triplet_grid_{tag}.png").is_file()
        # Change seed deliberately: the checkpoint buffer, not regeneration, must win.
        config.update(max_steps=11, resume_checkpoint=str(run_dir / "latest.pt"),
                      resume_optimizer=True, random_projection_seed=123)
        with patch("src.train.iter_batches_forever", side_effect=capture_batches):
            train(config)
        assert len(batch_sizes) == 11, batch_sizes
        resumed = torch.load(run_dir / "latest.pt", map_location="cpu")
        assert torch.equal(matrix, resumed["addition_model"]["projector.matrix"])
        before = json.loads((run_dir / "v3_codebook_mapping_best_1.json").read_text())
        assert before["label_samples_balanced"]
        print(f"PASS {variant}: 10 GPU steps + resume; V3/S frozen; 8D objective; best visuals", flush=True)
        print(f"Observed training batch sizes: {batch_sizes}", flush=True)
        del captured, v3, checkpoint, resumed
        torch.cuda.empty_cache()


if __name__ == "__main__":
    main()
