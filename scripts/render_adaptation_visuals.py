from __future__ import annotations

import argparse
from pathlib import Path

import torch

from src.adapt import (
    build_teacher_addition_model,
    estimate_adaptation_source_mapping,
    evaluate_content_recognition,
    mapping_to_int_labels,
    write_confusion,
)
from src.adaptation_visuals import adaptation_visual_tag, write_adaptation_visual_bundle
from src.train import choose_device, resolve_path, resolve_v3_checkpoint
from src.v3_wrapper import FrozenV3, load_yaml, save_json


def _cpu_state(module: torch.nn.Module) -> dict[str, torch.Tensor]:
    return {
        name: value.detach().cpu().clone()
        for name, value in module.state_dict().items()
    }


def _load_state(
    *,
    v3: FrozenV3,
    addition_model: torch.nn.Module,
    v3_state: dict[str, torch.Tensor],
    addition_state: dict[str, torch.Tensor],
    checkpoint_path: Path | None,
) -> int:
    v3.model.load_state_dict(v3_state)
    addition_model.load_state_dict(addition_state)
    if checkpoint_path is None:
        return 0
    checkpoint = torch.load(checkpoint_path, map_location=v3.device)
    v3.model.load_state_dict(checkpoint["v3_model"])
    addition_model.load_state_dict(checkpoint["addition_model"])
    return int(checkpoint.get("step", 0))


@torch.no_grad()
def render_run(run_dir: Path, device_name: str) -> dict:
    run_dir = run_dir.resolve()
    config = load_yaml(run_dir / "config.yaml")
    config.setdefault("adaptation_visual_enabled", True)
    config.setdefault("adaptation_visual_interval", 2000)
    config.setdefault("adaptation_visual_num_addition_examples", 8)
    config.setdefault("adaptation_visual_max_styles", 8)
    config.setdefault("adaptation_visual_sample_seed", 20260924)
    device = choose_device(device_name)
    v3_config_path, v3_checkpoint_path = resolve_v3_checkpoint(
        config["v3_config"], config["v3_checkpoint"]
    )
    v3 = FrozenV3(
        v3_root=resolve_path(config["v3_root"]),
        v3_config_path=v3_config_path,
        v3_checkpoint_path=v3_checkpoint_path,
        device=device,
        trainable=False,
        freeze_codebook=True,
    )
    addition_model, _, _ = build_teacher_addition_model(
        v3, config["source_plus_checkpoint"]
    )
    source_v3_state = _cpu_state(v3.model)
    source_addition_state = _cpu_state(addition_model)
    fixed_mapping_path = run_dir / "source_code_to_letter_mapping_initial.json"
    if fixed_mapping_path.exists():
        import json

        fixed_mapping = json.loads(fixed_mapping_path.read_text(encoding="utf-8"))
    else:
        fixed_mapping = estimate_adaptation_source_mapping(v3, config)
    fixed_code_to_label = mapping_to_int_labels(fixed_mapping)
    symbols = str(config["content_symbols"])
    recognition_kwargs = {
        "fixed_code_to_label": fixed_code_to_label,
        "batch_size": int(config["eval_batch_size"]),
        "fragment_len": int(config["fragment_len"]),
        "content_symbols": symbols,
        "operation_label_count": int(config["number_max"]) + 1,
    }
    states = [
        ("baseline", None),
        ("best", run_dir / "best_1.pt"),
        ("final", run_dir / "latest.pt"),
    ]
    results = {}
    for kind, checkpoint_path in states:
        if checkpoint_path is not None and not checkpoint_path.exists():
            continue
        step = _load_state(
            v3=v3,
            addition_model=addition_model,
            v3_state=source_v3_state,
            addition_state=source_addition_state,
            checkpoint_path=checkpoint_path,
        )
        current_mapping = estimate_adaptation_source_mapping(v3, config)
        current_code_to_label = mapping_to_int_labels(current_mapping)
        val_recognition = evaluate_content_recognition(
            v3,
            config["ood_val_dir"],
            current_code_to_label=current_code_to_label,
            max_pages=int(config.get("val_max_pages", 0)),
            **recognition_kwargs,
        )
        test_recognition = evaluate_content_recognition(
            v3,
            config["ood_test_dir"],
            current_code_to_label=current_code_to_label,
            max_pages=int(config.get("ood_test_max_pages", 0)),
            **recognition_kwargs,
        )
        if kind == "baseline":
            tag = adaptation_visual_tag(kind="baseline")
            state_label = "baseline (before adaptation)"
        else:
            tag = adaptation_visual_tag(kind=kind, step=step)
            state_label = f"{kind} checkpoint (step {step})"
        visual_result = write_adaptation_visual_bundle(
            v3=v3,
            addition_model=addition_model,
            config=config,
            run_dir=run_dir,
            tag=tag,
            state_label=state_label,
            current_source_mapping=current_mapping,
            recognition=val_recognition,
        )
        write_confusion(
            run_dir / "vis" / f"ood_confusion_{kind}.png",
            test_recognition["confusion"],
            f"AGUSA OOD {kind} (current mapping)",
            content_symbols=symbols,
        )
        write_confusion(
            run_dir / "vis" / f"ood_confusion_{kind}_fixed.png",
            test_recognition["fixed_confusion"],
            f"AGUSA OOD {kind} (fixed mapping)",
            content_symbols=symbols,
        )
        results[kind] = {
            "step": step,
            "val_operation_accuracy": val_recognition["operation_accuracy"],
            "test_operation_accuracy": test_recognition["operation_accuracy"],
            "test_fixed_operation_accuracy": test_recognition[
                "fixed_operation_accuracy"
            ],
            "visuals": visual_result,
        }
    save_json(results, run_dir / "adaptation_visuals_posthoc.json")
    return results


def main() -> None:
    parser = argparse.ArgumentParser(
        description="Backfill AGUSA baseline/best/final visual diagnostics."
    )
    parser.add_argument("--run-dir", required=True)
    parser.add_argument("--device", default="cuda")
    args = parser.parse_args()
    results = render_run(Path(args.run_dir), args.device)
    for state, values in results.items():
        print(
            f"{state}: step={values['step']} "
            f"val_operation_acc={values['val_operation_accuracy']:.4f} "
            f"test_operation_acc={values['test_operation_accuracy']:.4f}"
        )


if __name__ == "__main__":
    main()
