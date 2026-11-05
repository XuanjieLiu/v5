"""Training-only gradient calibration or CUDA smoke; requires SLURM GPU."""
import argparse
import json
import math
import os
from pathlib import Path
from statistics import median

import torch

from src.adapt import _state_snapshot, _max_state_drift
from src.finetune_v3 import build_finetune_model, finetune, resolve_finetune_config
from src.pipelines.frozen_operator import (
    build_finetune_teacher, frozen_operator_loss, encoder_gradient_diagnostics,
)
from src.pipelines.v3_finetuning import forward_finetune_page, make_random_style_finetune_loader
from src.train import build_v3_loss, setup_seed
from src.v3_wrapper import load_yaml


TEACHER = "runs/20261008-2208__hex_k16_mean_rank2_codeRecon_h2048x3_bs64_s0_20k/best_1.pt"


def calibrate(output_dir):
    output_dir.mkdir(parents=True, exist_ok=True)
    records = []
    for subset in (0, 1):
        config = load_yaml("configs/hex_rank2_v3only_ood_randomtriplet_structure0_1ppstyle_10k.yaml")
        config.update(adaptation_mode="v3_frozen_operator_ood", source_plus_checkpoint=TEACHER,
                      finetune_subset_seed=subset, plus_loss_weight=1., target_grad_weight=1., num_workers=0)
        config = resolve_finetune_config(config)
        setup_seed(config["seed"])
        scratch = Path("runs") / f"smoke_arithmetic_calibration_{os.environ['SLURM_JOB_ID']}_sub{subset}"
        scratch.mkdir(parents=True, exist_ok=True)
        v3, _ = build_finetune_model(config, scratch, torch.device("cuda"))
        teacher = build_finetune_teacher(v3, config)
        teacher_initial, vq_initial = _state_snapshot(teacher), _state_snapshot(v3.model.vq)
        buffers = {k: v.detach().clone() for k, v in v3.model.named_buffers()}
        loss_fn = build_v3_loss(v3, include_rank=False)
        loader = make_random_style_finetune_loader(config, Path(config["ood_adapt_dir"]), training=True)
        batches = []
        for batch in loader:
            with torch.no_grad():
                for key, value in v3.model.named_buffers():
                    value.copy_(buffers[key])
            output = forward_finetune_page(v3, loss_fn, batch)
            arithmetic, _ = frozen_operator_loss(v3, teacher, output.content_vq, config)
            norms = encoder_gradient_diagnostics(v3, output.losses["total_loss"], arithmetic["raw_arithmetic_loss"])
            pred = torch.autograd.grad(arithmetic["pred_direction_loss"], output.content_vq, retain_graph=True)[0]
            target = torch.autograd.grad(arithmetic["target_direction_loss"], output.content_vq, retain_graph=True)[0]
            assert float(pred[:, 2].abs().max()) == float(target[:, :2].abs().max()) == 0
            assert float(pred[:, :2].norm()) > 0 and float(target[:, 2].norm()) > 0
            decoder = torch.autograd.grad(arithmetic["raw_arithmetic_loss"], list(v3.model.decoder.parameters()),
                                          retain_graph=True, allow_unused=True)
            assert all(g is None for g in decoder)
            assert all(p.grad is None for p in teacher.parameters())
            assert _max_state_drift(teacher, teacher_initial) == _max_state_drift(v3.model.vq, vq_initial) == 0
            batches.append({**norms, "v3_loss": float(output.losses["total_loss"].detach()),
                            "raw_arithmetic_loss": float(arithmetic["raw_arithmetic_loss"].detach())})
            del output, arithmetic, pred, target, decoder
            if len(batches) == 8:
                break
        base = median(r["optim_v3_encoder_grad_norm"] for r in batches)
        addition = median(r["optim_arithmetic_encoder_grad_norm"] for r in batches)
        assert base > 0 and addition > 0 and all(math.isfinite(v) for r in batches for v in r.values())
        records.append({"subset_seed": subset, "batches": batches,
                        "median_v3_encoder_norm": base, "median_raw_arithmetic_encoder_norm": addition,
                        "weight_for_ten_percent": .1 * base / addition})
        del v3, teacher, teacher_initial, vq_initial, buffers
        torch.cuda.empty_cache()
    weight = min(.01, *(r["weight_for_ten_percent"] for r in records))
    # Round down to two significant digits, using the same conservative scalar in both arms.
    exponent = math.floor(math.log10(weight))
    weight = math.floor(weight / 10 ** (exponent - 1)) * 10 ** (exponent - 1)
    for row in records:
        row["selected_weight_median_gradient_ratio"] = weight * row["median_raw_arithmetic_encoder_norm"] / row["median_v3_encoder_norm"]
    payload = {"job_id": os.environ["SLURM_JOB_ID"], "protocol": "8 training-only batches per subset; no optimizer steps or eval labels",
               "shared_plus_loss_weight": weight, "target_grad_weight": 1., "subsets": records}
    (output_dir / "calibration.json").write_text(json.dumps(payload, indent=2, allow_nan=False) + "\n")
    print(json.dumps(payload, indent=2), flush=True)


def smoke(config_path):
    config = load_yaml(config_path)
    subset = config["finetune_subset_seed"]
    run_name = f"smoke_{os.environ['SLURM_JOB_ID']}__frozen_operator_sub{subset}"
    config.update(run_name=run_name, max_steps=10, eval_interval=5, adaptation_visual_interval=5,
                  num_workers=0, mapping_max_pages=8, val_max_pages=8, source_replay_val_max_pages=8,
                  ood_test_max_pages=8, seen_test_max_pages=8, adaptation_visual_max_styles=2)
    directory = finetune(config)
    rows = [json.loads(line) for line in (directory / "metrics.jsonl").read_text().splitlines()]
    assert [r["step"] for r in rows] == [0, 1, 5, 10]
    for row in rows:
        assert row["plus_max_abs_drift"] == row["plus_grad_norm"] == 0
        assert row["codebook_max_abs_drift"] == row["vq_grad_norm"] == 0
        assert math.isfinite(row["val_combined_objective"])
        assert row["val_addition_count"] == 8 and row["val_label_majority_code_count"] == 136
        if row["step"] == 0:
            continue
        assert row["encoder_grad_norm"] > 0 and row["decoder_grad_norm"] > 0
        assert row["optim_arithmetic_encoder_grad_norm"] > 0
        assert row["optim_image_count"] == 510 and row["bn_max_abs_drift"] > 0
        assert math.isclose(row["optim_loss"], row["optim_ood_v3_total_loss"] + row["optim_weighted_arithmetic_loss"], rel_tol=1e-5)
    checkpoint = torch.load(directory / "latest.pt", map_location="cpu", weights_only=False)
    teacher = torch.load(TEACHER, map_location="cpu", weights_only=False)
    source = torch.load(config["v3_checkpoint"], map_location="cpu", weights_only=False)["model"]
    assert checkpoint["step"] == 10
    assert all(torch.equal(v, checkpoint["addition_model"][k]) for k, v in teacher["addition_model"].items())
    assert all(torch.equal(v, checkpoint["v3_model"][k]) for k, v in source.items() if k.startswith("vq."))
    for name in ("adaptation_curves.png", "loss_curves.png", "ood_addition_baseline.png"):
        assert (directory / "vis" / name).exists(), name
    print("FROZEN_OPERATOR_SMOKE_PASS", directory, flush=True)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--calibrate-output")
    parser.add_argument("--smoke-config", action="append", default=[])
    args = parser.parse_args()
    assert os.environ.get("SLURM_JOB_ID") and torch.cuda.is_available()
    print("CUDA", torch.cuda.get_device_name(0), flush=True)
    if args.calibrate_output:
        calibrate(Path(args.calibrate_output))
    for config in args.smoke_config:
        smoke(config)


if __name__ == "__main__":
    main()
