"""H24 CUDA smoke and matched-data audit; never run on the login node."""
import json
import math
import os
from pathlib import Path
from unittest.mock import patch

import torch

from src.adapt import _state_snapshot, _max_state_drift
from src.finetune_v3 import build_finetune_model, finetune
from src.pipelines.v3_finetuning import make_random_style_finetune_loader
from src.v3_wrapper import load_yaml


CASES = (
    ("hex_rank2_v3only_ood_randomtriplet_structure0_1ppstyle_subset1_opencb_10k",
     "20261025-1000__hex_rank2_v3only_ood_randomtriplet_struct0_1ppstyle_sub1_bs170_s0_10k"),
    ("hex_rank2_finetune_codeRecon_1ppstyle_sub1_addw0049_opencb_10k",
     "20261025-1110__hex_rank2_finetune_codeRecon_1ppstyle_sub1_addw0049_s0_10k"),
)


def main():
    assert os.environ.get("SLURM_JOB_ID") and torch.cuda.is_available()
    torch.set_num_threads(4)
    print("CUDA", torch.cuda.get_device_name(0), flush=True)
    results = []
    for stem, control in CASES:
        config = load_yaml(f"configs/{stem}.yaml")
        teacher_case = config["adaptation_mode"] == "v3_frozen_operator_ood"
        old_config = load_yaml(f"configs/{stem.replace('_opencb', '')}.yaml")
        assert {k for k in config.keys() | old_config.keys() if config.get(k) != old_config.get(k)} == {
            "run_name", "ood_update_codebook"}
        loader = make_random_style_finetune_loader(config, Path(config["ood_adapt_dir"]), training=True)
        manifest = loader.dataset.sampling_manifest()
        old_manifest = json.loads(Path(f"runs/{control}/training_data_manifest.json").read_text())
        assert manifest["pages"] == old_manifest["pages"]
        assert manifest["selected_fragment_count"] == 128
        assert config["finetune_subset_seed"] == 1 and config["seed"] == 0
        del loader
        config.update(run_name=f"smoke_{os.environ['SLURM_JOB_ID']}__{stem}", max_steps=10,
                      eval_interval=5, adaptation_visual_interval=5, num_workers=0,
                      mapping_max_pages=8, val_max_pages=8, source_replay_val_max_pages=8,
                      ood_test_max_pages=8, seen_test_max_pages=8, adaptation_visual_max_styles=2)
        calls, initial = [], {}

        def build(*args, **kwargs):
            v3, params = build_finetune_model(*args, **kwargs)
            initial.update(_state_snapshot(v3.model.vq))
            pending = []

            def before(module, inputs, kwargs):
                freeze = kwargs.get("freeze_codebook", True)
                pending.append((_state_snapshot(module), module.training, freeze))
                if not module.training:
                    assert freeze and not torch.is_grad_enabled()

            def after(module, inputs, output):
                state, training, freeze = pending.pop()
                drift = _max_state_drift(module, state)
                if freeze or not training:
                    assert drift == 0, "Prediction/eval updated EMA"
                calls.append({"training": training, "freeze": freeze, "drift": drift})

            v3.model.vq.register_forward_pre_hook(before, with_kwargs=True)
            v3.model.vq.register_forward_hook(after)
            return v3, params

        with patch("src.finetune_v3.build_finetune_model", side_effect=build):
            directory = finetune(config)
        rows = [json.loads(line) for line in (directory / "metrics.jsonl").read_text().splitlines()]
        assert [r["step"] for r in rows] == [0, 1, 5, 10]
        update_calls = [c for c in calls if c["training"] and not c["freeze"]]
        prediction_calls = [c for c in calls if c["training"] and c["freeze"]]
        assert len(update_calls) == 10 and all(c["drift"] > 0 for c in update_calls)
        assert len(prediction_calls) == (10 if teacher_case else 0)
        for row in rows:
            assert math.isfinite(row["val_objective"])
            assert row["optim_ood_update_codebook"] and row["vq_grad_norm"] == 0
            if teacher_case:
                assert row["plus_max_abs_drift"] == row["plus_grad_norm"] == 0
                assert row["val_label_majority_code_count"] == 136
            if row["step"]:
                assert row["codebook_atom_mean_l2_drift"] > 0
                assert row["encoder_grad_norm"] > 0 and row["decoder_grad_norm"] > 0
                assert row["optim_image_count"] == 510 and row["bn_max_abs_drift"] > 0
                parts = [row[f"optim_weighted_{name}_loss"] for name in
                         ("recon", "content", "style", "sample", "fragment", "commit")]
                parts.append(row.get("optim_weighted_arithmetic_loss", 0))
                assert all(math.isfinite(v) for v in parts)
                assert math.isclose(sum(parts), row["optim_loss"], rel_tol=1e-5, abs_tol=1e-6)
                if teacher_case:
                    assert row["optim_arithmetic_encoder_grad_norm"] > 0
        saved = torch.load(directory / "latest.pt", map_location="cpu", weights_only=False)
        vq_state = {k[3:]: v for k, v in saved["v3_model"].items() if k.startswith("vq.")}
        changed = [key for key, value in initial.items() if not torch.equal(value, vq_state[key])]
        assert changed and any(key.endswith("embed") for key in changed)
        assert all(key.startswith("_codebook.") for key in changed), changed
        if teacher_case:
            teacher = torch.load(config["source_plus_checkpoint"], map_location="cpu", weights_only=False)
            assert all(torch.equal(v, saved["addition_model"][k]) for k, v in teacher["addition_model"].items())
            del teacher
        else:
            assert "addition_model" not in saved
        assert all((directory / "vis" / name).exists() for name in
                   ("codebook_drift.png", "loss_curves.png", "adaptation_curves.png",
                    "ood_reconstruction_baseline.png", "source_reconstruction_baseline.png"))
        results.append({"config": stem, "smoke_run": str(directory), "teacher": teacher_case,
                        "matched_subset": True, "changed_vq_state_keys": changed,
                        "image_ema_update_calls": len(update_calls),
                        "prediction_frozen_calls": len(prediction_calls),
                        "readonly_eval_calls": sum(not c["training"] for c in calls),
                        "final_smoke_metrics": rows[-1]})
        print("OPEN_CODEBOOK_SMOKE_PASS", stem, flush=True)
        del saved, initial, calls
        torch.cuda.empty_cache()
    output = Path("experiment_records/posthoc/20261031_open_codebook_preflight")
    output.mkdir(parents=True, exist_ok=True)
    (output / "checks.json").write_text(json.dumps({"job_id": os.environ["SLURM_JOB_ID"],
                                                  "cases": results}, indent=2, allow_nan=False) + "\n")


if __name__ == "__main__":
    main()
