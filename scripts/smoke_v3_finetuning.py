"""Run only inside a SLURM CUDA allocation."""
import argparse
import json
import math
from unittest.mock import patch

import torch

from src.finetune_v3 import finetune, build_finetune_model
from src.v3_wrapper import load_yaml


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--stamp", required=True)
    parser.add_argument("--triplets", action="store_true")
    parser.add_argument("--random-triplets", action="store_true")
    args = parser.parse_args()
    assert torch.cuda.is_available()
    print("CUDA", torch.cuda.get_device_name(0), flush=True)
    cases = ("triplet_structure1", "triplet_structure0") if args.triplets else ("mean", "fragment")
    if args.random_triplets:
        cases = ("randomtriplet_structure0",)
    for mode in cases:
        config = load_yaml(f"configs/hex_rank2_v3only_ood_{mode}_10k.yaml")
        config.update(
            run_name=f"smoke_{args.stamp}__v3only_{mode}", max_steps=10,
            eval_interval=5, adaptation_visual_interval=5, num_workers=0,
            mapping_max_pages=8, val_max_pages=8, source_replay_val_max_pages=8,
            ood_test_max_pages=8, seen_test_max_pages=8, adaptation_visual_max_styles=2,
        )
        initial = {}
        training_shapes = []

        def capture(*args, **kwargs):
            v3, params = build_finetune_model(*args, **kwargs)
            initial.update({k: v.detach().cpu().clone() for k, v in v3.model.state_dict().items()})
            def observe_input(model, inputs):
                if model.training:
                    training_shapes.append(tuple(inputs[0].shape))
            v3.model.register_forward_pre_hook(observe_input)
            return v3, params

        with patch("src.finetune_v3.build_finetune_model", side_effect=capture), \
             patch("src.adapt.build_teacher_addition_model", side_effect=AssertionError("No teacher")):
            run_dir = finetune(config)
        rows = [json.loads(line) for line in (run_dir / "metrics.jsonl").read_text().splitlines()]
        assert [r["step"] for r in rows] == [0, 1, 5, 10]
        if args.triplets or args.random_triplets:
            assert training_shapes == [(170, 3, 3, 48, 32)] * 10, training_shapes
            manifest = json.loads((run_dir / "validation_triplets.json").read_text())
            assert len(manifest["samples"]) == 8
            assert all(row["numbers"][0] + row["numbers"][1] == row["numbers"][2]
                       for row in manifest["samples"])
            if args.random_triplets:
                assert any(len(set(row["style_labels"])) > 1 for row in manifest["samples"])
                assert all(len(row["page_paths"]) == 3 for row in manifest["samples"])
        for row in rows:
            for key in ("val_objective", "source_val_v3_total_loss",
                        "source_val_oracle_one_to_one_accuracy", "source_assignment_agreement", "mlccr_16"):
                assert math.isfinite(row[key]), key
            assert row["codebook_max_abs_drift"] == row["vq_grad_norm"] == 0
            if row["step"] == 0:
                continue
            assert row["encoder_grad_norm"] > 0 and row["decoder_grad_norm"] > 0
            assert row["bn_max_abs_drift"] > 0
            parts = [row[f"optim_weighted_{name}_loss"]
                     for name in ("recon", "content", "style", "sample", "fragment", "commit")]
            assert all(math.isfinite(v) for v in parts)
            assert math.isclose(sum(parts), row["optim_loss"], rel_tol=1e-5, abs_tol=1e-6)
            assert not row["optim_ood_v3_rank_loss"]
            if args.triplets or args.random_triplets:
                assert math.isfinite(row["ood_full_page_v3_total_loss"])
                assert row["optim_input_fragments"] == 3
                assert row["optim_batch_samples"] == 170 and row["optim_image_count"] == 510
                if mode.endswith("0"):
                    assert sum(row[f"optim_weighted_{name}_loss"]
                               for name in ("content", "style", "sample", "fragment")) == 0
        ckpt = torch.load(run_dir / "latest.pt", map_location="cpu")
        assert "addition_model" not in ckpt and "v3_model" in ckpt
        assert ckpt["config"]["decoder_style_mode"] == config["decoder_style_mode"]
        assert all(torch.equal(v, ckpt["v3_model"][key])
                   for key, v in initial.items() if key.startswith("vq."))
        for component in ("encoder", "decoder"):
            assert any(not torch.equal(v, ckpt["v3_model"][key])
                       for key, v in initial.items() if key.startswith(component + "."))
        assert any(not torch.equal(v, ckpt["v3_model"][key])
                   for key, v in initial.items() if key.endswith("num_batches_tracked"))
        for name in ("loss_curves.png", "adaptation_curves.png", "per_style_recognition.png",
                     "ood_foreground_color_curves.png", "ood_reconstruction_baseline.png",
                     "source_reconstruction_baseline.png", "ood_code_match_step_00000010_current.png"):
            assert (run_dir / "vis" / name).exists(), name
        assert not list((run_dir / "vis").glob("*addition*.png"))
        best = json.loads((run_dir / "best_1_evaluation.json").read_text())
        assert (run_dir / "vis" / f"ood_reconstruction_best_step_{best['step']:08d}.png").exists()
        print(f"PASS {mode}: full loss finite, encoder/decoder+BN update, exact frozen VQ, no teacher", flush=True)
        del initial, ckpt
        torch.cuda.empty_cache()


if __name__ == "__main__":
    main()
