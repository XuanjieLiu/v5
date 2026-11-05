"""SLURM-only K32 initialization and full-entrypoint, formal-batch GPU smoke."""
import csv
import argparse
import json
import os
from pathlib import Path
import shutil
from tempfile import TemporaryDirectory

import numpy as np
import torch

from src.adapt import sha256_file
from src.finetune_content import resolve_config, prepare, train
from src.train import resolve_path
from src.v3_wrapper import load_yaml, save_json


ROOT = Path(__file__).resolve().parents[1]
OUTPUT = ROOT / "experiment_records/posthoc/20261101_ssce_k32_preflight"


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--replay", type=int, choices=(0, 1), default=1)
    parser.add_argument("--allcontent-ood", action="store_true",
                        help="Check the all-new-style old16/new6 replay factorial")
    args = parser.parse_args()
    if args.allcontent_ood and not args.replay:
        parser.error("The registered all-content OOD arms require replay1")
    assert os.environ.get("SLURM_JOB_ID") and torch.cuda.is_available()
    torch.set_num_threads(4)
    output = OUTPUT if args.replay else ROOT / "experiment_records/posthoc/20261101_ssce_k32_replay0_preflight"
    if args.allcontent_ood:
        output = ROOT / "experiment_records/posthoc/20261101_ssce_k32_allcontent_ood_preflight"
    output.mkdir(parents=True, exist_ok=True)
    mode = "mixed_replay1" if args.replay else "replay0"
    prefix = "hex_rank2_allcontent_ood_k32" if args.allcontent_ood else "hex_rank2_newcontent_k32"
    configs = [resolve_config(load_yaml(ROOT / f"configs/{prefix}_{mode}_v3loss{w}_s0_10k.yaml")) for w in (0, 1)]
    if args.allcontent_ood:
        from collections import Counter
        from generate_hex_datasets import OOD_STYLES, S_LIST
        from src.pipelines.content_expansion import page_loader
        assert {k for k in configs[0] if configs[0][k] != configs[1][k]} == {"run_name", "finetune_structure_loss_weight"}
        manifest = {}
        all_hashes = set()
        for domain, symbols in (("old", "0123456789abcdef"), ("new", "ABCDEF")):
            root = resolve_path(configs[0][f"{domain}_data_root"])
            data = json.loads((root / "manifest.json").read_text())
            assert data["alphabet"] == symbols and set(data["styles"]) == set(OOD_STYLES)
            assert set(data["styles"]).isdisjoint(S_LIST)
            expected = {(split, style): n for split, n in data["pages_per_style"].items() for style in OOD_STYLES}
            assert Counter((e["split"], e["style"]) for e in data["entries"]) == expected
            assert len({Path(e["path"]).name for e in data["entries"]}) == len(data["entries"])
            for entry in data["entries"]:
                assert len(entry["text"]) == len(symbols) and set(entry["text"]) == set(symbols)
                assert entry["sha256"] == sha256_file(root / entry["path"])
                assert entry["sha256"] not in all_hashes
                all_hashes.add(entry["sha256"])
            for split in ("train", "val", "test"):
                loader = page_loader(configs[0], domain, split, pages_per_style=1)
                batch = next(iter(loader))
                assert batch["images"].shape == (8, len(symbols), 3, 48, 32)
                assert (batch["style_labels"] == batch["style_labels"][:, :1]).all()
                assert set(batch["style_name"]) == set(OOD_STYLES)
                assert torch.equal(batch["content_labels"].sort(1).values,
                                   torch.arange(len(symbols)).expand(8, -1))
            manifest[domain] = {k: v for k, v in data.items() if k != "entries"}
            manifest[domain].update(manifest_sha256=sha256_file(root / "manifest.json"),
                                    page_count=len(data["entries"]))
        save_json(manifest, output / "dataset_audit.json")
        print("ALL_CONTENT_OOD_DATA_AUDIT_PASS", flush=True)
    image_count = 384 * (1 + args.replay)
    path = resolve_path(configs[0]["expanded_checkpoint"])
    if not path.exists():
        prepare(configs[0])
    expanded = torch.load(path, map_location="cpu", weights_only=False)
    source = torch.load(resolve_path(configs[0]["v3_checkpoint"]), map_location="cpu", weights_only=False)["model"]
    assert expanded["content_codebook_size"] == 32
    for key, value in source.items():
        actual = expanded["model"][key]
        assert torch.equal(value, actual if actual.shape == value.shape else actual[:, :16]), key
    shared_hash = sha256_file(path)
    checks = []
    initial_counts = None
    for weight, config in enumerate(configs):
        with TemporaryDirectory(prefix="ssce_k32_") as temp:
            cfg = {**config, "output_root": temp, "run_name": "smoke", "max_steps": 10,
                   "eval_interval": 5, "visual_interval": 10, "mapping_pages_per_style": 1,
                   "val_pages_per_style": 1, "test_pages_per_style": 1, "num_workers": 0}
            train(cfg)
            directory = Path(temp) / "smoke"
            summary = json.loads((directory / "adaptation_summary.json").read_text())
            rows = [json.loads(x) for x in (directory / "metrics.jsonl").read_text().splitlines()]
            assert [r["step"] for r in rows] == [0, 1, 5, 10]
            with (directory / "metrics.csv").open() as f:
                csv_rows = list(csv.DictReader(f))
            for row in rows:
                assert row["joint_oracle_one_to_one"] is None
                assert row["new_hungarian_accuracy"] is row["old_hungarian_accuracy"] is None
                assert np.isfinite(row["joint_code_purity"]) and np.isfinite(row["joint_majority_recognition"])
                assert row["n_codes"] == 32 and row["n_labels"] == 22
                if row["step"]:
                    assert row["encoder_grad_norm"] > 0 and row["decoder_grad_norm"] > 0
                    assert row["vq_grad_norm"] == 0 and row["optim_image_count"] == image_count
                    assert np.isfinite(row["optim_loss"])
                    assert np.isclose(row["optim_loss"], row["optim_new_total_loss"] + row["optim_weighted_old_loss"])
                    if not args.replay:
                        assert row["optim_old_total_loss"] == row["optim_weighted_old_loss"] == 0
                        assert row["optim_old_recon_loss"] == row["optim_old_v3_loss"] == 0
            assert all(r["joint_oracle_one_to_one"] == "" for r in csv_rows)
            for state in ("baseline", "best", "final"):
                payload = summary[state]
                assert np.asarray(payload["joint"]["counts"]).shape == (22, 32)
                assert payload["mapping"]["hungarian"] is None
                assert payload["mapping"]["metric_policy"] == "majority_and_purity"
            baseline = summary["baseline"]["joint"]["counts"]
            if initial_counts is None:
                initial_counts = baseline
            else:
                assert baseline == initial_counts
            if not args.replay:
                # Evaluation does not depend on whether old images are optimized.
                reference = json.loads((OUTPUT / "v3loss0/metrics.jsonl").read_text().splitlines()[0])
                for key in ("new_accuracy", "old_accuracy", "joint_code_purity", "joint_majority_recognition"):
                    assert rows[0][key] == reference[key]
            checkpoint = torch.load(directory / "latest.pt", map_location="cpu", weights_only=False)
            assert checkpoint["step"] == 10
            assert checkpoint["v3_model"]["vq._codebook.embed"].shape[1] == 32
            assert not torch.equal(checkpoint["v3_model"]["vq._codebook.embed"], expanded["model"]["vq._codebook.embed"])
            arm = output / f"v3loss{weight}"
            arm.mkdir(exist_ok=True)
            for filename in ("config.yaml", "metrics.csv", "metrics.jsonl"):
                shutil.copy2(directory / filename, arm / filename)
            for filename in ("content_curves.png", "loss_curves.png", "joint_code_match_step_00000010.png",
                             "codebook_reconstruction_step_00000010.png"):
                shutil.copy2(directory / "vis" / filename, arm / filename)
            checks.append(dict(v3_loss_weight=weight, expanded_sha256=shared_hash,
                               replay_enabled=bool(args.replay), formal_batch_images=image_count, steps=10, final_metrics=rows[-1],
                               eval_state_drift=0, joint_counts_shape=[22, 32],
                               initial_prefix_exact=True, checkpoint_shape_valid=True))
            del checkpoint
        torch.cuda.empty_cache()
        print("K32_SMOKE_ARM_PASS", weight, flush=True)
    save_json({"job_id": os.environ["SLURM_JOB_ID"], "checks": checks}, output / "checks.json")
    print("K32_PREFLIGHT_PASS", flush=True)


if __name__ == "__main__":
    main()
