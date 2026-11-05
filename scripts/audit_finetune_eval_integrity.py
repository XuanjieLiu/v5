"""Read-only CUDA evaluation, gradient/state and pixel-overlap audit for V3 FT."""
from __future__ import annotations

import argparse
from collections import Counter
from contextlib import ExitStack
import hashlib
import json
import os
from pathlib import Path
import sys
from unittest.mock import patch

import torch
from PIL import Image

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from src.adapt import (
    collect_page_code_indices, estimate_adaptation_source_mapping,
    evaluate_content_recognition, make_limited_page_loader, mapping_to_int_labels,
)
from src.adaptation_visuals import write_adaptation_visual_bundle
from src.data import RandomStyleV3TripletDataset
from src.pipelines.v3_finetuning import configure_finetune_parameters, make_random_style_finetune_loader
from src.train import build_v3_loss, evaluate_v3_page_loss, resolve_path, setup_seed
from src.v3_wrapper import FrozenV3, load_yaml, save_json


def read_json(path):
    return json.loads(path.read_text())


def pixel_hashes(paths):
    page_hashes, fragment_hashes = set(), set()
    for path in paths:
        with Image.open(path) as image:
            image = image.convert("RGB")
            assert image.size == (512, 48), path
            page_hashes.add(hashlib.sha256(image.tobytes()).hexdigest())
            for position in range(16):
                crop = image.crop((32 * position, 0, 32 * (position + 1), 48))
                fragment_hashes.add(hashlib.sha256(crop.tobytes()).hexdigest())
    return page_hashes, fragment_hashes


def snapshot(model):
    return {key: value.detach().cpu().clone() for key, value in model.state_dict().items()}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--run-dir", required=True)
    parser.add_argument("--output-dir", required=True)
    args = parser.parse_args()
    if not os.environ.get("SLURM_JOB_ID") or not torch.cuda.is_available():
        raise RuntimeError("Run the audit on an allocated CUDA node, never login")
    assert torch.is_grad_enabled(), "Do not mask helper failures with a global no_grad context"
    torch.set_num_threads(4)
    run_dir, output = resolve_path(args.run_dir), resolve_path(args.output_dir)
    output.mkdir(parents=True, exist_ok=True)
    config = load_yaml(run_dir / "config.yaml")
    setup_seed(int(config["seed"]))
    summary = read_json(run_dir / "adaptation_summary.json")
    manifest = read_json(run_dir / "training_data_manifest.json")
    data_root = resolve_path(config["ood_adapt_dir"]).parent
    symbols = config["content_symbols"]
    selected_paths = {Path(page["path"]).resolve() for page in manifest["pages"]}
    data = RandomStyleV3TripletDataset(
        data_root / "adapt", content_symbols=symbols, fragment_len=32,
        pages_per_style=int(config["finetune_train_pages_per_style"]),
        subset_seed=int(config["finetune_subset_seed"]), deterministic=True, sample_seed=917)
    assert {record.path.resolve() for record in data.records} == selected_paths
    sampled = set()
    for index in range(len(data)):
        row = data[index]
        sampled.update(Path(path).resolve() for path in row["page_paths"])
    assert sampled <= selected_paths
    print("Training loader sampled only the declared subset", flush=True)

    train_hashes = pixel_hashes(sorted(selected_paths))
    overlap, split_hashes = {}, {}
    for split in ("val", "test"):
        paths = sorted((data_root / split).glob("*.png"))
        assert selected_paths.isdisjoint(path.resolve() for path in paths)
        hashes = pixel_hashes(paths)
        split_hashes[split] = hashes
        overlap[split] = {
            "pages": len(paths), "unique_pixel_pages": len(hashes[0]),
            "unique_pixel_fragments": len(hashes[1]),
            "training_page_pixel_overlap": len(train_hashes[0] & hashes[0]),
            "training_fragment_pixel_overlap": len(train_hashes[1] & hashes[1]),
        }
        assert overlap[split]["training_page_pixel_overlap"] == 0
        assert overlap[split]["training_fragment_pixel_overlap"] == 0
    assert not split_hashes["val"][0] & split_hashes["test"][0]
    assert not split_hashes["val"][1] & split_hashes["test"][1]
    print("No exact page/fragment pixel overlap with validation or test", flush=True)

    v3 = FrozenV3(resolve_path(config["v3_root"]), run_dir / "v3_effective_config.yaml",
                  None, torch.device("cuda"), trainable=True, freeze_codebook=True)
    configure_finetune_parameters(v3)
    initial = torch.load(resolve_path(config["v3_checkpoint"]), map_location="cpu", weights_only=False)["model"]
    fixed = mapping_to_int_labels(read_json(run_dir / "source_code_to_letter_mapping_initial.json"))
    states = {}
    for state_name, filename, expected in (
        ("initial", None, summary["baseline"]),
        ("best", "best_1.pt", summary["best"]),
        ("final", "latest.pt", summary["final"]),
    ):
        if filename:
            checkpoint = torch.load(run_dir / filename, map_location="cpu", weights_only=False)
            model_state = checkpoint["v3_model"]
            assert checkpoint["step"] == expected["step"]
        else:
            model_state = initial
        v3.model.load_state_dict(model_state, strict=True)
        assert all(torch.equal(model_state[key], value) for key, value in initial.items() if key.startswith("vq."))
        v3.eval()
        v3.model.zero_grad(set_to_none=True)
        sentinel = next(v3.model.encoder.parameters())
        sentinel.grad = torch.ones_like(sentinel)
        before = snapshot(v3.model)
        hook_calls, captured_codes = Counter(), []
        phase = "mapping"

        def observe(name):
            def hook(module, inputs, outputs):
                assert not torch.is_grad_enabled(), (state_name, name, phase)
                assert not module.training, (state_name, name, phase)
                assert not any(m.training for m in module.modules() if isinstance(m, torch.nn.modules.batchnorm._BatchNorm))
                hook_calls[f"{phase}_{name}"] += 1
                if name == "vq" and phase == "recognition":
                    captured_codes.append(outputs[1].detach().reshape(-1).cpu())
            return hook

        handles = [module.register_forward_hook(observe(name)) for name, module in
                   (("encoder", v3.model.encoder), ("vq", v3.model.vq), ("decoder", v3.model.decoder))]
        try:
            with ExitStack() as stack:
                for method in ("torch.optim.AdamW.step", "torch.Tensor.backward", "torch.autograd.backward"):
                    stack.enter_context(patch(method, side_effect=AssertionError("Evaluation must never optimize")))
                mapping = estimate_adaptation_source_mapping(v3, config)
                current = mapping_to_int_labels(mapping)
                phase = "recognition"
                actual = evaluate_content_recognition(
                    v3, config["ood_test_dir"], current_code_to_label=current, fixed_code_to_label=fixed,
                    batch_size=int(config["eval_page_batch_size"]), fragment_len=32,
                    content_symbols=symbols, operation_label_count=16, max_pages=0)
                assert actual["all_correct"] == expected["ood_test"]["all_correct"]
                assert actual["confusion"] == expected["ood_test"]["confusion"]
                assert actual["page_records"] == expected["ood_test"]["page_records"]
                codes = torch.cat(captured_codes)
                truth = torch.tensor([symbols.index(symbol) for page in actual["page_records"]
                                      for symbol in Path(page["page_path"]).stem.rsplit("_", 1)[0]])
                predicted = torch.tensor([current.get(int(code), -1) for code in codes])
                assert codes.numel() == truth.numel() == 32768
                assert (predicted == truth).sum().item() == actual["all_correct"]
                assert torch.bincount(truth, minlength=16).tolist() == [2048] * 16
                rotated_accuracy = float(((predicted + 1) % 16 == truth).float().mean())
                assert rotated_accuracy < .15

                phase = "validation"
                loader = make_random_style_finetune_loader(config, resolve_path(config["ood_val_dir"]), training=False)
                val_records = []
                for batch in loader:
                    val_records.extend({"page_paths": list(paths), "numbers": numbers,
                                        "positions": positions, "style_labels": styles}
                                       for paths, numbers, positions, styles in zip(
                                           zip(*batch["page_paths"]), batch["sampled_numbers"].tolist(),
                                           batch["fragment_positions"].tolist(), batch["style_labels"].tolist()))
                assert val_records == read_json(run_dir / "validation_triplets.json")["samples"]
                loss = evaluate_v3_page_loss(v3, build_v3_loss(v3, include_rank=False), loader)
                saved_val_loss = expected["ood_val_v3_loss"]["v3_total_loss"]
                print(f"{state_name}: validation loss {loss['v3_total_loss']:.12g}, saved {saved_val_loss:.12g}", flush=True)
                assert abs(loss["v3_total_loss"] - saved_val_loss) < 1e-7
                phase = "assignment"
                source_loader = make_limited_page_loader(
                    config["source_replay_val_dir"], batch_size=8, fragment_len=32,
                    n_fragments=16, content_symbols=symbols, max_pages=8)
                collect_page_code_indices(v3, source_loader)
                phase = "visuals"
                visual_tag = "baseline" if state_name == "initial" else f"{state_name}_step_{expected['step']:08d}"
                write_adaptation_visual_bundle(
                    v3=v3, addition_model=None, config={**config, "adaptation_visual_max_styles": 1},
                    run_dir=output, tag=visual_tag, state_label=f"Read-only integrity audit: {state_name}",
                    current_source_mapping=mapping, recognition=actual, domain="ood")
                phase = "constant_image_control"
                with torch.no_grad():
                    _, _, _, zero_indices, _ = v3.encode_and_quantize(
                        torch.zeros(8, 16, 3, 48, 32, device=v3.device), freeze_codebook=True)
                assert zero_indices.unique().numel() == 1
                zero_predictions = current.get(int(zero_indices.reshape(-1)[0]), -1)
                constant_accuracy = float((torch.arange(16) == zero_predictions).float().mean())
                assert constant_accuracy <= 1 / 16
        finally:
            for handle in handles:
                handle.remove()
        assert all(torch.equal(before[key], value.detach().cpu()) for key, value in v3.model.state_dict().items())
        assert torch.equal(sentinel.grad, torch.ones_like(sentinel))
        assert all(p.grad is None for p in v3.model.parameters() if p is not sentinel)
        result = {
            "step": expected["step"], "recomputed_correct": actual["all_correct"],
            "count": actual["all_total"], "accuracy": actual["all_accuracy"],
            "fixed_accuracy": actual["fixed_all_accuracy"], "oracle_accuracy": actual["oracle_one_to_one_accuracy"],
            "manual_count_matches": True, "validation_objective": loss["v3_total_loss"],
            "state_and_grads_exactly_unchanged": True, "all_forwards_no_grad_and_eval": True,
            "source_mapping_unchanged_from_initial": current == fixed,
            "rotated_mapping_accuracy": rotated_accuracy, "constant_image_accuracy": constant_accuracy,
            "observed_forwards": dict(hook_calls),
        }
        states[state_name] = result
        print(json.dumps({"state": state_name, **result}), flush=True)
    save_json({"job_id": os.environ["SLURM_JOB_ID"], "run": run_dir.name,
               "selected_pages": len(selected_paths), "sampled_pages": len(sampled),
               "selected_unique_pixel_fragments": len(train_hashes[1]),
               "pixel_overlap": overlap, "states": states}, output / "audit.json")
    print("INTEGRITY_AUDIT_PASS", output, flush=True)


if __name__ == "__main__":
    main()
