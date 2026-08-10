import csv
import json
import tempfile
import unittest
from pathlib import Path

import yaml

from scripts.collect_run_manifest import ROOT, row_for_run


class RunManifestTest(unittest.TestCase):
    def test_adaptation_run_schema_and_formal_classification(self):
        runs_dir = ROOT / "runs"
        runs_dir.mkdir(exist_ok=True)
        with tempfile.TemporaryDirectory(prefix="manifest_adapt_", dir=runs_dir) as temp_dir:
            run_dir = Path(temp_dir)
            config = {
                "adaptation_mode": "bifoa",
                "v3_checkpoint": "source-v3.pt",
                "source_plus_checkpoint": "teacher.pt",
            }
            (run_dir / "config.yaml").write_text(yaml.safe_dump(config), encoding="utf-8")
            with (run_dir / "metrics.csv").open("w", newline="", encoding="utf-8") as handle:
                writer = csv.DictWriter(
                    handle,
                    fieldnames=[
                        "step",
                        "val_au_accuracy",
                        "val_az_accuracy",
                        "val_objective",
                        "codebook_max_abs_drift",
                        "plus_max_abs_drift",
                    ],
                )
                writer.writeheader()
                writer.writerow(
                    {
                        "step": 1,
                        "val_au_accuracy": 0.4,
                        "val_az_accuracy": 0.35,
                        "val_objective": 2.0,
                        "codebook_max_abs_drift": 0.0,
                        "plus_max_abs_drift": 0.0,
                    }
                )
                writer.writerow(
                    {
                        "step": 10,
                        "val_au_accuracy": 0.5,
                        "val_az_accuracy": 0.45,
                        "val_objective": 1.5,
                        "codebook_max_abs_drift": 0.0,
                        "plus_max_abs_drift": 0.0,
                    }
                )
            (run_dir / "adaptation_summary.json").write_text(
                json.dumps({"adaptation_mode": "bifoa"}), encoding="utf-8"
            )

            row = row_for_run(run_dir, f"`{run_dir.name}`")

            self.assertEqual(row["run_type"], "adaptation")
            self.assertEqual(row["run_class"], "formal")
            self.assertEqual(row["best_val_au_step"], "10")
            self.assertEqual(row["best_val_objective"], "1.5")
            self.assertEqual(row["final_codebook_max_abs_drift"], "0.0")
            self.assertTrue(row["summary_path"].endswith("adaptation_summary.json"))

    def test_zero_shot_summary_without_metrics(self):
        runs_dir = ROOT / "runs"
        runs_dir.mkdir(exist_ok=True)
        with tempfile.TemporaryDirectory(prefix="manifest_zero_", dir=runs_dir) as temp_dir:
            run_dir = Path(temp_dir)
            config = {
                "adaptation_mode": "zero_shot",
                "max_steps": 0,
                "v3_checkpoint": "source-v3.pt",
                "source_plus_checkpoint": "teacher.pt",
            }
            (run_dir / "config.yaml").write_text(yaml.safe_dump(config), encoding="utf-8")
            summary = {
                "adaptation_mode": "zero_shot",
                "baseline": {
                    "ood_val": {"au_accuracy": 0.49},
                    "ood_test": {"au_accuracy": 0.46, "az_accuracy": 0.50},
                    "seen_test": {"au_accuracy": 0.82},
                },
                "final": {
                    "ood_val": {"au_accuracy": 0.49, "az_accuracy": 0.52},
                    "ood_test": {"au_accuracy": 0.46, "az_accuracy": 0.50},
                    "seen_test": {"au_accuracy": 0.82},
                },
                "delta_ood_test_au": 0.0,
            }
            (run_dir / "adaptation_summary.json").write_text(
                json.dumps(summary), encoding="utf-8"
            )

            row = row_for_run(run_dir, f"`{run_dir.name}`")

            self.assertEqual(row["run_type"], "adaptation")
            self.assertEqual(row["final_step"], "0")
            self.assertEqual(row["baseline_ood_test_au_accuracy"], "0.46")
            self.assertEqual(row["final_ood_test_az_accuracy"], "0.5")
            self.assertEqual(row["final_seen_test_au_accuracy"], "0.82")
            self.assertEqual(row["delta_ood_test_au"], "0.0")


if __name__ == "__main__":
    unittest.main()
