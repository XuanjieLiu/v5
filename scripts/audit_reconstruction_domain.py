from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

import torch


ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from src.adapt import estimate_adaptation_source_mapping
from src.data import STYLE_NAMES, UppercasePageIndex
from src.posthoc import (
    build_reconstruction_manifest,
    plot_reconstruction_grid,
    reconstruct_manifest,
    source_count_matrix,
)
from src.train import choose_device, resolve_path, resolve_v3_checkpoint
from src.v3_diagnostics import hungarian_code_assignment
from src.v3_wrapper import FrozenV3, load_yaml


def main() -> None:
    parser = argparse.ArgumentParser(
        description="Render initial/best/final V3 reconstructions for one data domain."
    )
    parser.add_argument("--run-dir", type=Path, required=True)
    parser.add_argument("--data-dir", default=None)
    parser.add_argument("--styles", nargs="+", default=STYLE_NAMES)
    parser.add_argument("--output-dir", type=Path, default=None)
    parser.add_argument("--prefix", default="source_replay_reconstruction")
    parser.add_argument("--sample-seed", type=int, default=20260827)
    parser.add_argument("--device", default="cuda")
    args = parser.parse_args()

    run_dir = args.run_dir.resolve()
    config = load_yaml(run_dir / "config.yaml")
    data_dir = resolve_path(args.data_dir or config["source_replay_val_dir"])
    output_dir = (
        args.output_dir.resolve()
        if args.output_dir is not None
        else run_dir / "posthoc"
    )
    output_dir.mkdir(parents=True, exist_ok=True)
    device = torch.device(choose_device(args.device))
    v3_config, source_checkpoint = resolve_v3_checkpoint(
        config["v3_config"], config["v3_checkpoint"]
    )
    v3 = FrozenV3(
        resolve_path(config["v3_root"]),
        v3_config,
        source_checkpoint,
        device,
        trainable=False,
        freeze_codebook=True,
    )
    initial_state = {
        key: value.detach().cpu().clone()
        for key, value in v3.model.state_dict().items()
    }
    page_index = UppercasePageIndex(
        data_dir, fragment_len=int(config["fragment_len"])
    )
    manifest = build_reconstruction_manifest(
        page_index,
        seed=args.sample_seed,
        styles=args.styles,
    )
    (output_dir / f"{args.prefix}_manifest.json").write_text(
        json.dumps(
            {
                "data_dir": str(data_dir),
                "styles": args.styles,
                "seed": args.sample_seed,
                "samples": manifest,
            },
            indent=2,
        ),
        encoding="utf-8",
    )

    for state, checkpoint_name in (
        ("initial", None),
        ("best", "best_1.pt"),
        ("final", "latest.pt"),
    ):
        if checkpoint_name is None:
            v3.model.load_state_dict(initial_state)
            checkpoint_path = source_checkpoint
            step = 0
        else:
            checkpoint_path = run_dir / checkpoint_name
            checkpoint = torch.load(checkpoint_path, map_location=device)
            v3.model.load_state_dict(checkpoint["v3_model"])
            step = int(checkpoint.get("step", 0))
        v3.eval()
        mapping = estimate_adaptation_source_mapping(v3, config)
        counts = source_count_matrix(
            mapping, n_codes=int(v3.model.vq.codebook.size(0))
        )
        hungarian = hungarian_code_assignment(counts)
        code_to_label = {
            int(code): int(label)
            for code, label in hungarian["code_to_label"].items()
        }
        originals, reconstructions, rows = reconstruct_manifest(
            v3,
            manifest,
            code_to_label,
            fragment_len=int(config["fragment_len"]),
            batch_size=int(config.get("eval_batch_size", 8)),
        )
        plot_reconstruction_grid(
            originals,
            reconstructions,
            rows,
            output_dir / f"{args.prefix}_{state}.png",
            styles=args.styles,
        )
        (output_dir / f"{args.prefix}_{state}.json").write_text(
            json.dumps(
                {
                    "state": state,
                    "step": step,
                    "checkpoint": str(checkpoint_path),
                    "source_hungarian": hungarian,
                    "samples": rows,
                },
                indent=2,
            ),
            encoding="utf-8",
        )
        print(f"rendered state={state} step={step}")


if __name__ == "__main__":
    main()
