"""Run only inside a SLURM CUDA allocation."""
import argparse
import json
import math
import os
from pathlib import Path
from unittest.mock import patch

import torch

from src.finetune_v3 import finetune, build_finetune_model
from src.v3_wrapper import load_yaml


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--stamp", required=True)
    parser.add_argument("--triplets", action="store_true")
    parser.add_argument("--random-triplets", action="store_true")
    parser.add_argument("--fewshot", action="store_true")
    parser.add_argument("--config", action="append", default=[],
                        help="Explicit V3-only configs to smoke instead of the named recipe presets")
    parser.add_argument("--pages-per-style", type=int, default=16,
                        help="Training pages per style for the --fewshot config")
    args = parser.parse_args()
    if args.pages_per_style <= 0 or (not args.fewshot and args.pages_per_style != 16):
        parser.error("--pages-per-style must be positive and used with --fewshot")
    if args.config and (args.triplets or args.random_triplets or args.fewshot):
        parser.error("--config cannot be combined with recipe presets")
    assert os.environ.get("SLURM_JOB_ID"), "Run smoke inside a SLURM allocation"
    assert torch.cuda.is_available()
    print("CUDA", torch.cuda.get_device_name(0), flush=True)
    cases = ("triplet_structure1", "triplet_structure0") if args.triplets else ("mean", "fragment")
    if args.random_triplets:
        cases = ("randomtriplet_structure0",)
    if args.fewshot:
        cases = (f"randomtriplet_structure0_{args.pages_per_style}ppstyle",)
    paths = args.config or [f"configs/hex_rank2_v3only_ood_{mode}_10k.yaml" for mode in cases]
    for path in paths:
        config = load_yaml(path)
        mode = Path(path).stem
        update_bn = config.get("finetune_update_bn_stats", True)
        triplet_case = config.get("finetune_input_mode") in {"same_style_triplet", "random_style_triplet"}
        iid_case = config.get("finetune_input_mode") == "iid_image"
        restricted = iid_case and config["finetune_cell_split"] != "full"
        random_case = config.get("finetune_input_mode") == "random_style_triplet"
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
        if iid_case:
            assert training_shapes == [(510, 1, 3, 48, 32)] * 10, training_shapes
            assert not (run_dir / "validation_triplets.json").exists()
            train = json.loads((run_dir / "training_data_manifest.json").read_text())
            val = json.loads((run_dir / "validation_data_manifest.json").read_text())
            assert train["sampling"] == "uniform_with_replacement"
            cap = config.get("finetune_train_images_per_cell")
            assert train["selected_fragment_count"] == (16384 if restricted or cap else 32768)
            if cap:
                assert train["images_per_cell"] == cap == 128 and len(train["subset_sha256"]) == 64
                assert all(len(page["content_indices"]) == 8 for page in train["pages"])
                assert "subset_sha256" not in val
            assert train["eligible_content_indices"] == val["eligible_content_indices"]
            assert len(val["style_order"]) == 8 and set(val["style_page_counts"].values()) == {1}
            summary = json.loads((run_dir / "adaptation_summary.json").read_text())
            for key in ("baseline", "best", "final"):
                validation = summary[key]["ood_val"]["fixed_by_exposure"]
                assert validation["heldout"]["count"] == 0
                assert validation["exposed"]["count"] == (64 if restricted else 128)
                test = summary[key]["ood_test"]
                assert test["fixed_by_exposure"]["heldout"]["count"] == (64 if restricted else 0)
                assert all(cell["count"] == 1 for cells in test["fixed_by_cell"].values() for cell in cells)
                assert all(group["count"] == 64 for group in test["fixed_by_parity"].values())
                for parity, scores in test["remapped_by_parity"].items():
                    assert scores["count"] == sum(map(sum, scores["code_label_counts"])) == 64
                    assert 0 <= scores["oracle_one_to_one_accuracy"] <= scores["code_purity"] <= 1
                    assert test["fixed_by_parity"][parity]["accuracy"] <= scores["code_purity"]
                    expected = not restricted or parity == (
                        "odd" if config["finetune_cell_split"] == "complement" else "even")
                    assert (summary[key]["ood_val"]["remapped_by_parity"][parity] is not None) == expected
                correct = sum(group["correct"] for group in test["fixed_by_exposure"].values())
                assert correct / 128 == test["fixed_all_accuracy"]
        if triplet_case:
            assert training_shapes == [(170, 3, 3, 48, 32)] * 10, training_shapes
            manifest = json.loads((run_dir / "validation_triplets.json").read_text())
            assert len(manifest["samples"]) == 8
            assert all(row["numbers"][0] + row["numbers"][1] == row["numbers"][2]
                       for row in manifest["samples"])
            if random_case:
                assert any(len(set(row["style_labels"])) > 1 for row in manifest["samples"])
                assert all(len(row["page_paths"]) == 3 for row in manifest["samples"])
        if args.fewshot:
            manifest = json.loads((run_dir / "training_data_manifest.json").read_text())
            pages_per_style = args.pages_per_style
            assert config["finetune_train_pages_per_style"] == pages_per_style
            assert manifest["selected_page_count"] == 8 * pages_per_style
            assert manifest["selected_fragment_count"] == 8 * pages_per_style * 16
            assert manifest["triplet_draws_per_traversal"] == 2048
            assert manifest["full_batches_per_traversal"] == 12
            assert len(manifest["style_page_counts"]) == 8
            assert set(manifest["style_page_counts"].values()) == {pages_per_style}
            assert {n for values in manifest["color_character_counts"].values()
                    for n in values.values()} == {pages_per_style}
            selected_names = {Path(row["path"]).name for row in manifest["pages"]}
            assert len(selected_names) == 8 * pages_per_style
            for split in ("ood_val_dir", "ood_test_dir"):
                assert selected_names.isdisjoint(p.name for p in Path(config[split]).glob("*.png"))
        for row in rows:
            for key in ("val_objective", "source_val_v3_total_loss",
                        "source_val_oracle_one_to_one_accuracy", "source_assignment_agreement", "mlccr_16"):
                assert math.isfinite(row[key]), key
            assert row["codebook_max_abs_drift"] == row["vq_grad_norm"] == 0
            if row["step"] == 0:
                continue
            assert row["encoder_grad_norm"] > 0 and row["decoder_grad_norm"] > 0
            assert (row["bn_max_abs_drift"] > 0) == update_bn
            assert row["optim_bn_update_stats"] == update_bn
            assert row["optim_recon_weight"] == config.get("finetune_recon_loss_weight", 1.)
            parts = [row[f"optim_weighted_{name}_loss"]
                     for name in ("recon", "content", "style", "sample", "fragment", "commit")]
            assert all(math.isfinite(v) for v in parts)
            assert math.isclose(sum(parts), row["optim_loss"], rel_tol=1e-5, abs_tol=1e-6)
            assert not row["optim_ood_v3_rank_loss"]
            if iid_case:
                assert row["optim_input_fragments"] == 1
                assert row["optim_image_count"] == row["optim_batch_samples"] == 510
                assert math.isclose(row["optim_loss"], row["optim_ood_v3_recon_loss"]
                                    + .1 * row["optim_ood_v3_commit_loss"], rel_tol=1e-5, abs_tol=1e-6)
            if triplet_case:
                assert math.isfinite(row["ood_full_page_v3_total_loss"])
                assert row["optim_input_fragments"] == 3
                assert row["optim_batch_samples"] == 170 and row["optim_image_count"] == 510
                if config.get("finetune_structure_loss_weight", 1) == 0:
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
                   for key, v in initial.items() if key.endswith("num_batches_tracked")) == update_bn
        if not update_bn:
            assert all(torch.equal(v, ckpt["v3_model"][key]) for key, v in initial.items()
                       if key.endswith(("running_mean", "running_var", "num_batches_tracked")))
        for name in ("loss_curves.png", "adaptation_curves.png", "per_style_recognition.png",
                     "ood_foreground_color_curves.png", "ood_reconstruction_baseline.png",
                     "source_reconstruction_baseline.png", "ood_code_match_step_00000010_current.png"):
            assert (run_dir / "vis" / name).exists() == (not restricted or not name.startswith("ood_")), name
        assert not list((run_dir / "vis").glob("*addition*.png"))
        best = json.loads((run_dir / "best_1_evaluation.json").read_text())
        domain = "source" if restricted else "ood"
        assert (run_dir / "vis" / f"{domain}_reconstruction_best_step_{best['step']:08d}.png").exists()
        print(f"PASS {mode}: finite loss, encoder/decoder update, BN updates={update_bn}, frozen VQ, no teacher", flush=True)
        del initial, ckpt
        torch.cuda.empty_cache()


if __name__ == "__main__":
    main()
