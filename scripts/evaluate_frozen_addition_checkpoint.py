"""Re-evaluate frozen-V3 image-input operators without touching training state."""
from __future__ import annotations

import argparse
import inspect
import json
import math

import torch

from src.data import make_triplet_loader
from src.eval import (
    estimate_codebook_mapping,
    evaluate_label_majority_code_arithmetic,
    evaluate_loader,
    label_majority_codes_from_mapping,
)
from src.train import (
    build_addition_model,
    choose_device,
    code_mapping_to_number,
    flatten_eval,
    flatten_label_majority_code_eval,
    resolve_path,
    resolve_v3_checkpoint,
    setup_seed,
    sha256_file,
)
from src.v3_wrapper import FrozenV3, save_json
from src.visualize import plot_confusion, plot_heatmap, save_triplet_grid


@torch.no_grad()
def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--run-dir", required=True)
    parser.add_argument("--checkpoint", default="best_1.pt")
    parser.add_argument("--device", default="cuda")
    args = parser.parse_args()
    run_dir = resolve_path(args.run_dir)
    checkpoint_path = run_dir / args.checkpoint
    state = torch.load(checkpoint_path, map_location="cpu")
    config = dict(state["config"])
    if (config.get("train_v3", False)
            or config.get("train_input_mode") != "image"
            or config.get("operation_space", "identity") not in {"identity", "fixed_random"}
            or config.get("addition_supervision_mode", "perceptual_vq") != "perceptual_vq"):
        raise ValueError("This evaluator supports frozen-V3 perceptual image identity/fixed_random runs only.")
    setup_seed(int(config["seed"]))
    device = choose_device(args.device)
    v3_config, v3_checkpoint = resolve_v3_checkpoint(config["v3_config"], config["v3_checkpoint"])
    v3 = FrozenV3(resolve_path(config["v3_root"]), v3_config, v3_checkpoint,
                  device=device, trainable=False, freeze_codebook=True)
    if "v3_model" in state:
        v3.model.load_state_dict(state["v3_model"], strict=True)
    v3.eval()
    model, _, _ = build_addition_model(config, v3, device)
    model.load_state_dict(state["addition_model"], strict=True)
    model.eval()
    split = json.loads((run_dir / "split.json").read_text())
    triplets = split["eval"]
    symbols = config["content_symbols"]
    number_to_letter = dict(enumerate(symbols))
    mapping = estimate_codebook_mapping(
        v3, resolve_path(config["letter_train_dir"]),
        int(config["eval_batch_size"]), int(config["fragment_len"]),
        int(config["mapping_max_pages"]), content_symbols=symbols,
    )
    code_to_number = code_mapping_to_number(mapping, number_to_letter)
    loader = make_triplet_loader(
        triplets=triplets, letter_dir=resolve_path(config["letter_eval_dir"]),
        number_to_letter=number_to_letter, batch_size=int(config["eval_batch_size"]),
        fragment_len=int(config["fragment_len"]), deterministic=True,
        sample_seed=int(config["seed"]) + 20000, shuffle=False, num_workers=0,
        samples_per_triplet=int(config.get("eval_image_triplets_per_pair", 1)),
        content_symbols=symbols,
    )
    # Reuse evaluator defaults, overriding exactly the saved objective settings.
    kwargs = {key: config[key] for key in inspect.signature(evaluate_loader).parameters
              if key in config}
    result = evaluate_loader(
        addition_model=model, v3_wrapper=v3, loader=loader,
        code_to_number=code_to_number, fixed_code_to_number=code_to_number,
        number_count=int(config["number_max"]) + 1, **kwargs,
    )
    lmca = evaluate_label_majority_code_arithmetic(
        addition_model=model, v3_wrapper=v3, triplets=triplets,
        label_to_code=label_majority_codes_from_mapping(mapping),
    )
    step = int(state["step"])
    stem = checkpoint_path.stem
    tag = f"{stem}_step_{step}"
    report = {
        "checkpoint": checkpoint_path.name, "step": step,
        "checkpoint_sha256": sha256_file(checkpoint_path),
        "source_v3_checkpoint": str(v3_checkpoint),
        "source_v3_sha256": sha256_file(v3_checkpoint),
        "selection_metric": config.get("checkpoint_selection_metric", "loss"),
        "selection_value": state["eval_metrics"][config.get("checkpoint_selection_metric", "loss")],
        **flatten_eval("eval", result), **flatten_label_majority_code_eval("eval", lmca),
        "imperfect_number_pairs": [
            {"a": int(a), "b": int(b), "c": int(c),
             "accuracy": float(result["heatmap"][a, b]),
             "count": int(result["heatmap_total"][a, b])}
            for a, b, c in triplets if result["heatmap"][a, b] < 1.0
        ],
    }
    save_json(report, run_dir / f"{stem}_evaluation.json")
    save_json(mapping, run_dir / f"v3_codebook_mapping_{stem}.json")
    save_json({key: [[x if math.isfinite(x) else None for x in row]
                     for row in value.tolist()] for key, value in result.items()
               if hasattr(value, "tolist")}, run_dir / f"{stem}_addition_matrices.json")
    vis = run_dir / "vis"
    vis.mkdir(exist_ok=True)
    plot_heatmap(result["heatmap"], vis / f"eval_addition_heatmap_{tag}.png",
                 f"Best step {step} | number accuracy {result['number_accuracy']:.4%}\n",
                 total=result["heatmap_total"])
    plot_confusion(result["confusion"], vis / f"eval_confusion_{tag}.png")
    save_triplet_grid(
        model, v3, loader, vis / f"triplet_grid_{tag}.png",
        num_examples=int(config["vis_num_examples"]),
        sample_seed=int(config.get("vis_sample_seed", config["seed"])),
        step=step, source_name=f"eval/test {tag}", code_to_number=code_to_number,
    )
    print(json.dumps(report, indent=2), flush=True)


if __name__ == "__main__":
    main()
