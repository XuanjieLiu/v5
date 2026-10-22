"""CUDA-only integration check for native codeRecon OOD adaptation."""
import argparse
from contextlib import nullcontext
import json
import math
from pathlib import Path
from unittest.mock import patch

import torch

from src.adapt import adapt
from src.v3_wrapper import FrozenV3, load_yaml


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--stamp", required=True)
    parser.add_argument("--configs", nargs="+", default=None)
    args = parser.parse_args()
    assert torch.cuda.is_available(), "Run this smoke in a SLURM GPU allocation."
    print("CUDA", torch.cuda.get_device_name(0), flush=True)
    config_paths = args.configs or [
        f"configs/hex_rank2_codeRecon_adapt_recon1{suffix}_10k.yaml"
        for suffix in ("", "_tripletv3s01")
    ]
    for config_path in config_paths:
        config = load_yaml(config_path)
        config.update(
            run_name=f"smoke_{args.stamp}__{Path(config_path).stem}",
            max_steps=10, eval_interval=5, num_workers=0,
            mapping_max_pages=8, val_max_pages=8, ood_test_max_pages=8,
            seen_test_max_pages=8, source_replay_val_max_pages=8,
            adaptation_visual_interval=5, adaptation_visual_max_styles=2,
            adaptation_visual_num_addition_examples=4,
        )
        captured = {}

        def capture(*args, **kwargs):
            v3 = FrozenV3(*args, **kwargs)
            captured["vq"] = {k: v.cpu().clone() for k, v in v3.model.vq.state_dict().items()}
            captured["encoder"] = {k: v.cpu().clone() for k, v in v3.model.encoder.named_parameters()}
            captured["decoder"] = {k: v.cpu().clone() for k, v in v3.model.decoder.named_parameters()}
            captured["bn"] = {k: v.cpu().clone() for k, v in v3.model.named_buffers()
                              if k.endswith(("running_mean", "running_var", "num_batches_tracked"))}
            captured["v3"] = v3
            return v3

        replay_enabled = bool(config.get("source_replay_enabled", False))
        no_replay_guard = (
            nullcontext() if replay_enabled else
            patch("src.adapt.forward_v3_page", side_effect=AssertionError("Source training must not run"))
        )
        with patch("src.adapt.FrozenV3", side_effect=capture), no_replay_guard:
            run_dir = adapt(config)
        rows = [json.loads(line) for line in (run_dir / "metrics.jsonl").read_text().splitlines()]
        assert [r["step"] for r in rows] == [1, 5, 10]
        for row in rows:
            for key in ("optim_loss", "optim_pred_mse_loss", "optim_target_mse_loss",
                        "optim_pred_commit_loss", "optim_triplet_self_recon_loss"):
                assert math.isfinite(row[key]), (key, row[key])
            if replay_enabled:
                for key in ("optim_source_v3_total_loss", "optim_source_v3_rank_loss"):
                    assert math.isfinite(row[key]), (key, row[key])
            else:
                assert row["optim_weighted_source_v3_loss"] == 0.
                assert row["source_grad_norm"] == 0.
                assert row.get("optim_source_v3_total_loss") is None
            if config.get("source_replay_val_dir"):
                for key in ("source_val_v3_total_loss", "source_val_v3_recon_loss",
                            "source_val_au_accuracy", "source_assignment_agreement"):
                    assert math.isfinite(row[key]), (key, row[key])
            assert row["effective_target_grad_weight"] == 1.
            assert row["optim_target_vq_ce_loss"] == 0.
            assert row["optim_ood_codebook_update_enabled"] == 0.
            assert row["encoder_grad_norm"] > 0.
            assert row["decoder_grad_norm"] > 0.
            assert row["plus_grad_norm"] == 0.
            assert row["optim_encoder_lr"] == config["v3_adaptation_learning_rate"]
            assert row["optim_decoder_lr"] == config.get("decoder_adaptation_learning_rate", config["v3_adaptation_learning_rate"])
            assert math.isclose(row["optim_weighted_triplet_self_recon_loss"],
                                config["triplet_self_recon_loss_weight"] * row["optim_triplet_self_recon_loss"], rel_tol=1e-5)
            total = sum(row[k] for k in (
                "optim_weighted_source_v3_loss", "optim_weighted_arithmetic_loss",
                "optim_weighted_triplet_self_recon_loss", "optim_weighted_triplet_v3_structure_loss",
            ))
            assert math.isclose(row["optim_loss"], total, rel_tol=1e-5, abs_tol=1e-5)
            assert math.isclose(row["optim_weighted_pred_commit_loss"], .001 * row["optim_pred_commit_loss"], rel_tol=1e-5)
        checkpoint = torch.load(run_dir / "latest.pt", map_location="cpu")
        lr_groups = {g["name"]: g["lr"] for g in checkpoint["optimizer"]["param_groups"]}
        if "decoder_adaptation_learning_rate" in config:
            assert lr_groups == {"v3": config["v3_adaptation_learning_rate"], "decoder": config["decoder_adaptation_learning_rate"]}
        teacher = torch.load(config["source_plus_checkpoint"], map_location="cpu")
        assert all(torch.equal(v, teacher["addition_model"][k]) for k, v in checkpoint["addition_model"].items())
        state = checkpoint["v3_model"]
        assert all(torch.equal(state["vq." + k], v) for k, v in captured["vq"].items())
        if not replay_enabled:
            assert captured["bn"]
            assert all(torch.equal(state[k], v) for k, v in captured["bn"].items())
        for component in ("encoder", "decoder"):
            assert any(not torch.equal(state[component + "." + k], v) for k, v in captured[component].items())
        assert not any(p.requires_grad for p in captured["v3"].model.vq.parameters())
        for name in ("baseline.json", "adaptation_summary.json", "best_1_evaluation.json"):
            assert (run_dir / name).exists(), name
        if config.get("source_replay_val_dir"):
            for name in ("baseline.json", "best_1_evaluation.json"):
                evaluation = json.loads((run_dir / name).read_text())
                assert "source_val" in evaluation and "source_val_v3_loss" in evaluation
        for name in ("loss_curves.png", "adaptation_curves.png"):
            assert (run_dir / "vis" / name).exists(), name
        if config.get("adaptation_visual_foreground_metrics"):
            assert (run_dir / "vis/ood_foreground_color_curves.png").exists()
            visual = json.loads((run_dir / "vis/ood_visuals_step_00000010.json").read_text())
            assert visual["foreground_color"]["foreground_valid_count"] > 0
            assert math.isfinite(visual["foreground_color"]["foreground_rgb_mae"])
        print(f"PASS {config['run_name']}: 10 steps, frozen teacher/VQ, updated encoder/decoder, finite rank/structure/commit losses", flush=True)
        del captured, checkpoint, teacher
        torch.cuda.empty_cache()


if __name__ == "__main__":
    main()
