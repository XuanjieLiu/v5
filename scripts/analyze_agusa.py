#!/usr/bin/env python3
"""Compare AGUSA adaptation arms with a paired hierarchical bootstrap."""

from __future__ import annotations

import argparse
import json
from pathlib import Path

import numpy as np


def _load_page_accuracy(summary_path: Path) -> dict[str, float]:
    payload = json.loads(summary_path.read_text())
    records = payload["final"]["ood_test"]["page_records"]
    return {
        str(record["page_path"]): float(record["au_correct"]) / max(int(record["au_total"]), 1)
        for record in records
    }


def _paired_differences(treatment_path: Path, control_path: Path) -> np.ndarray:
    treatment = _load_page_accuracy(treatment_path)
    control = _load_page_accuracy(control_path)
    if set(treatment) != set(control):
        missing_treatment = sorted(set(control) - set(treatment))[:3]
        missing_control = sorted(set(treatment) - set(control))[:3]
        raise ValueError(
            "Test page sets differ between paired runs: "
            f"missing treatment={missing_treatment}, missing control={missing_control}"
        )
    return np.asarray(
        [treatment[path] - control[path] for path in sorted(treatment)], dtype=np.float64
    )


def hierarchical_bootstrap(
    paired_by_seed: list[np.ndarray],
    *,
    samples: int,
    seed: int,
) -> dict:
    if not paired_by_seed:
        raise ValueError("At least one paired seed is required.")
    rng = np.random.default_rng(seed)
    observed = float(np.mean([values.mean() for values in paired_by_seed]))
    bootstrap = np.empty(int(samples), dtype=np.float64)
    n_seeds = len(paired_by_seed)
    for sample_idx in range(int(samples)):
        selected_seeds = rng.integers(0, n_seeds, size=n_seeds)
        seed_means = []
        for seed_idx in selected_seeds:
            values = paired_by_seed[int(seed_idx)]
            selected_pages = rng.integers(0, len(values), size=len(values))
            seed_means.append(float(values[selected_pages].mean()))
        bootstrap[sample_idx] = float(np.mean(seed_means))
    lower, upper = np.quantile(bootstrap, [0.025, 0.975])
    return {
        "mean_difference": observed,
        "ci95_lower": float(lower),
        "ci95_upper": float(upper),
        "n_seeds": n_seeds,
        "pages_per_seed": [int(len(values)) for values in paired_by_seed],
        "bootstrap_samples": int(samples),
        "bootstrap_seed": int(seed),
    }


def _broadcast_controls(controls: list[Path], count: int) -> list[Path]:
    if len(controls) == count:
        return controls
    if len(controls) == 1:
        return controls * count
    raise ValueError(f"Expected one control summary or {count} seed-matched summaries.")


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--bifoa", nargs="+", type=Path, required=True)
    parser.add_argument("--zero_shot", nargs="+", type=Path, required=True)
    parser.add_argument("--recon_only", nargs="+", type=Path, required=True)
    parser.add_argument("--pred_only", nargs="+", type=Path, required=True)
    parser.add_argument("--bootstrap_samples", type=int, default=10000)
    parser.add_argument("--bootstrap_seed", type=int, default=7404)
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()

    result = {}
    for comparison, controls in (
        ("bifoa_minus_zero_shot", args.zero_shot),
        ("bifoa_minus_recon_only", args.recon_only),
        ("bifoa_minus_pred_only", args.pred_only),
    ):
        controls = _broadcast_controls(controls, len(args.bifoa))
        pairs = [
            _paired_differences(treatment, control)
            for treatment, control in zip(args.bifoa, controls)
        ]
        result[comparison] = hierarchical_bootstrap(
            pairs,
            samples=args.bootstrap_samples,
            seed=args.bootstrap_seed,
        )

    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(json.dumps(result, indent=2, sort_keys=True) + "\n")
    print(json.dumps(result, indent=2, sort_keys=True))


if __name__ == "__main__":
    main()
