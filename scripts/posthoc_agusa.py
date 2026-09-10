from __future__ import annotations

import argparse
import sys
from pathlib import Path

import torch


ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from src.posthoc import run_posthoc_evaluation
from src.train import choose_device
from src.visualize import plot_loss_curves


def discover_runs(runs_root: Path, since: str) -> list[Path]:
    matches = []
    for run_dir in sorted(runs_root.iterdir()):
        if not run_dir.is_dir() or "__agusa_" not in run_dir.name:
            continue
        date = run_dir.name.split("-", 1)[0]
        if date < since:
            continue
        required = (
            run_dir / "config.yaml",
            run_dir / "best_1.pt",
            run_dir / "latest.pt",
            run_dir / "adaptation_summary.json",
        )
        if all(path.is_file() for path in required):
            matches.append(run_dir)
    return matches


def main() -> None:
    parser = argparse.ArgumentParser(
        description="Checkpoint-level post-hoc analysis for completed AGUSA runs."
    )
    parser.add_argument(
        "--run-dir",
        action="append",
        type=Path,
        default=[],
        help="Completed AGUSA run directory. Repeat to evaluate multiple runs.",
    )
    parser.add_argument("--runs-root", type=Path, default=Path("runs"))
    parser.add_argument("--since", default="20260827")
    parser.add_argument(
        "--output-root",
        type=Path,
        default=Path("runs/posthoc/20260827_onward"),
    )
    parser.add_argument("--device", default="cuda")
    parser.add_argument("--sample-seed", type=int, default=20260827)
    parser.add_argument("--num-workers", type=int, default=4)
    parser.add_argument(
        "--max-pages-per-style",
        type=int,
        default=0,
        help="Positive value enables a balanced smoke subset; zero uses full OOD test.",
    )
    parser.add_argument(
        "--rerender-loss-curves",
        action="store_true",
        help="Regenerate each run's loss_curves.png with the current renderer.",
    )
    args = parser.parse_args()

    run_dirs = [path.resolve() for path in args.run_dir]
    if not run_dirs:
        run_dirs = discover_runs(args.runs_root.resolve(), args.since)
    if not run_dirs:
        raise SystemExit("No completed AGUSA runs matched the request.")

    for run_dir in run_dirs:
        if args.rerender_loss_curves:
            plot_loss_curves(
                run_dir / "metrics.csv", run_dir / "vis" / "loss_curves.png"
            )

    device = choose_device(args.device)
    print(f"device={device}")
    print(f"run_count={len(run_dirs)}")
    for run_dir in run_dirs:
        print(f"run={run_dir.name}")
    summaries = run_posthoc_evaluation(
        run_dirs,
        output_root=args.output_root.resolve(),
        device=torch.device(device),
        sample_seed=args.sample_seed,
        max_pages_per_style=args.max_pages_per_style,
        num_workers=args.num_workers,
    )
    for row in summaries:
        print(
            f"done run={row['run_name']} best_step={row['best_step']} "
            f"ood={row['initial_ood_recognition']:.4f}/"
            f"{row['best_ood_recognition']:.4f}/{row['final_ood_recognition']:.4f} "
            f"lmca={row['initial_lmca']:.4f}/{row['best_lmca']:.4f}/"
            f"{row['final_lmca']:.4f}"
        )


if __name__ == "__main__":
    main()
