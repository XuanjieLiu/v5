import unittest
from glob import glob
from pathlib import Path
from tempfile import TemporaryDirectory

import torch
from torch import nn
import numpy as np
from PIL import Image

from src.data import UppercasePageIndex
from src.plus_model import scale_gradient
from src.eval import compare_code_majority_mappings
from src.train import (
    append_metrics,
    backward_with_arithmetic_encoder_cap,
    build_optimizer,
    build_v3_scheduler,
    freeze_batchnorm_running_stats,
    gradient_ratio_limited_scale,
    initialize_addition_model,
    majority_mapping_can_change,
    preserve_torch_rng_state,
    scheduled_arithmetic_encoder_scale,
    set_module_trainable,
)
from src.v3_diagnostics import _assignment_metrics


class JointTrainUtilsTest(unittest.TestCase):
    def test_append_metrics_migrates_existing_csv_schema(self):
        with TemporaryDirectory() as temp_dir:
            metrics_csv = Path(temp_dir) / "metrics.csv"
            metrics_jsonl = Path(temp_dir) / "metrics.jsonl"
            append_metrics(metrics_csv, metrics_jsonl, {"step": 1, "old": 2.0})
            append_metrics(
                metrics_csv,
                metrics_jsonl,
                {"step": 2, "old": 3.0, "current_mapping": 0.75},
            )

            lines = metrics_csv.read_text(encoding="utf-8").splitlines()
            self.assertEqual(lines[0], "step,old,current_mapping")
            self.assertEqual(lines[1], "1,2.0,")
            self.assertEqual(lines[2], "2,3.0,0.75")

    def test_mutable_v3_forces_majority_mapping_refresh(self):
        frozen = {
            "v3_freeze_codebook": True,
            "pred_freeze_codebook": True,
        }
        self.assertFalse(majority_mapping_can_change(frozen, train_v3=False))
        self.assertTrue(majority_mapping_can_change(frozen, train_v3=True))
        self.assertTrue(
            majority_mapping_can_change(
                {**frozen, "v3_freeze_codebook": False}, train_v3=False
            )
        )
        self.assertTrue(
            majority_mapping_can_change(
                {**frozen, "pred_freeze_codebook": False}, train_v3=False
            )
        )

    def test_majority_mapping_agreement_detects_code_identity_swap(self):
        reference = {0: 0, 1: 1, 2: 22}
        current = {0: 1, 1: 0, 2: 22}

        overall = compare_code_majority_mappings(reference, current)
        au = compare_code_majority_mappings(reference, current, label_max=20)

        self.assertAlmostEqual(overall["agreement"], 1 / 3)
        self.assertEqual(overall["compared_code_count"], 3)
        self.assertEqual(au["agreement"], 0.0)
        self.assertEqual(au["compared_code_count"], 2)

        missing_code = compare_code_majority_mappings(reference, {0: 0, 1: 1})
        self.assertAlmostEqual(missing_code["agreement"], 2 / 3)
        self.assertEqual(missing_code["compared_code_count"], 3)

    def test_addition_weights_only_initialization_and_freezing(self):
        source = nn.Linear(3, 2)
        target = nn.Linear(3, 2)
        with torch.no_grad():
            source.weight.fill_(2.0)
            source.bias.fill_(-1.0)

        with TemporaryDirectory() as temp_dir:
            checkpoint_path = Path(temp_dir) / "teacher.pt"
            torch.save(
                {"step": 17, "addition_model": source.state_dict()},
                checkpoint_path,
            )
            metadata = initialize_addition_model(
                target, checkpoint_path, torch.device("cpu")
            )

        self.assertEqual(metadata["source_step"], 17)
        self.assertTrue(torch.equal(target.weight, source.weight))
        self.assertTrue(torch.equal(target.bias, source.bias))
        self.assertEqual(len(metadata["sha256"]), 64)

        set_module_trainable(target, False)
        self.assertFalse(target.training)
        self.assertTrue(all(not param.requires_grad for param in target.parameters()))

    def test_optimizer_excludes_frozen_addition_model(self):
        addition = nn.Linear(2, 2)
        set_module_trainable(addition, False)
        v3_model = nn.Linear(2, 2)
        v3 = type("V3Stub", (), {"model": v3_model})()

        optimizer = build_optimizer(
            addition,
            v3,
            {
                "train_v3": True,
                "learning_rate": 1e-4,
                "weight_decay": 0.0,
                "v3_learning_rate": 3e-6,
                "v3_weight_decay": 0.1,
            },
        )

        self.assertEqual([group["name"] for group in optimizer.param_groups], ["v3"])

    def test_gradient_scaling_preserves_forward_and_plus_gradient(self):
        source = torch.tensor([2.0], requires_grad=True)
        plus_weight = torch.tensor([3.0], requires_grad=True)
        output = scale_gradient(source, 0.001) * plus_weight

        self.assertEqual(float(output), 6.0)
        output.backward()

        self.assertAlmostEqual(float(source.grad), 0.003)
        self.assertEqual(float(plus_weight.grad), 2.0)

    def test_zero_gradient_scale_detaches_source_only(self):
        source = torch.tensor([2.0], requires_grad=True)
        plus_weight = torch.tensor([3.0], requires_grad=True)
        output = scale_gradient(source, 0.0) * plus_weight
        output.backward()

        self.assertEqual(float(source.grad), 0.0)
        self.assertEqual(float(plus_weight.grad), 2.0)

    def test_batchnorm_stats_freeze_without_blocking_gradients(self):
        module = nn.Sequential(nn.Linear(4, 4), nn.BatchNorm1d(4), nn.ReLU())
        module.train()
        batch_norm = module[1]
        mean_before = batch_norm.running_mean.clone()
        x = torch.randn(8, 4, requires_grad=True)

        with freeze_batchnorm_running_stats(module):
            output = module(x).sum()
        output.backward()

        self.assertTrue(module.training)
        self.assertTrue(batch_norm.training)
        self.assertTrue(torch.equal(mean_before, batch_norm.running_mean))
        self.assertGreater(float(x.grad.abs().sum()), 0.0)
        self.assertGreater(float(module[0].weight.grad.abs().sum()), 0.0)

    def test_v3_scheduler_changes_only_v3_group(self):
        plus = nn.Parameter(torch.ones(()))
        v3 = nn.Parameter(torch.ones(()))
        optimizer = torch.optim.AdamW(
            [
                {"name": "addition", "params": [plus], "lr": 1e-4},
                {"name": "v3", "params": [v3], "lr": 1e-3},
            ]
        )
        scheduler = build_v3_scheduler(
            optimizer,
            {
                "v3_lr_scheduler": "exponential_decay",
                "v3_lr_decay_factor": 0.98,
                "v3_lr_decay_epochs": 20,
                "v3_lr_decay_min_factor": 0.02,
                "v3_lr_warmup_epochs": 0,
            },
            steps_per_epoch=650,
        )

        optimizer.step()
        scheduler.step()

        self.assertAlmostEqual(optimizer.param_groups[0]["lr"], 1e-4)
        self.assertAlmostEqual(
            optimizer.param_groups[1]["lr"],
            1e-3 * 0.98 ** (1 / 20),
        )

    def test_arithmetic_scale_schedule_waits_then_warms_up(self):
        self.assertEqual(
            scheduled_arithmetic_encoder_scale(
                1.0, 100, start_step=100, warmup_steps=20
            ),
            0.0,
        )
        self.assertAlmostEqual(
            scheduled_arithmetic_encoder_scale(
                1.0, 110, start_step=100, warmup_steps=20
            ),
            0.5,
        )
        self.assertEqual(
            scheduled_arithmetic_encoder_scale(
                1.0, 120, start_step=100, warmup_steps=20
            ),
            1.0,
        )

    def test_ratio_cap_limits_encoder_but_not_plus_gradient(self):
        encoder_weight = nn.Parameter(torch.tensor(1.0))
        plus_weight = nn.Parameter(torch.tensor(2.0))
        optimizer = torch.optim.SGD(
            [
                {"name": "v3", "params": [encoder_weight], "lr": 0.1},
                {"name": "addition", "params": [plus_weight], "lr": 0.1},
            ]
        )
        v3_loss = 0.5 * encoder_weight.square()
        addition_loss = 50.0 * encoder_weight * plus_weight

        metrics = backward_with_arithmetic_encoder_cap(
            optimizer=optimizer,
            v3_loss=v3_loss,
            addition_loss=addition_loss,
            encoder_parameters=[encoder_weight],
            scale_ceiling=1.0,
            max_ratio=0.1,
        )

        self.assertAlmostEqual(metrics["v3_encoder_grad_norm"], 1.0)
        self.assertAlmostEqual(metrics["raw_arithmetic_encoder_grad_norm"], 100.0)
        self.assertAlmostEqual(metrics["effective_scale"], 0.001)
        self.assertAlmostEqual(metrics["applied_ratio"], 0.1)
        self.assertAlmostEqual(float(encoder_weight.grad), 1.1)
        self.assertAlmostEqual(float(plus_weight.grad), 50.0)

    def test_ratio_scale_respects_schedule_ceiling(self):
        self.assertEqual(
            gradient_ratio_limited_scale(
                scale_ceiling=0.05,
                v3_grad_norm=10.0,
                arithmetic_grad_norm=1.0,
                max_ratio=0.1,
            ),
            0.05,
        )

    def test_filesystem_record_order_matches_vvi_glob(self):
        letters = "ABCDEFGHIJKLMNOPQRSTUVWXYZ"
        with TemporaryDirectory() as temp_dir:
            root = Path(temp_dir)
            for suffix in ["red", "black", "teal"]:
                Image.new("RGB", (26 * 32, 48)).save(root / f"{letters}_{suffix}.png")

            filesystem = UppercasePageIndex(root, record_order="filesystem")
            sorted_index = UppercasePageIndex(root, record_order="sorted")

            self.assertEqual(
                [record.path.name for record in filesystem.records],
                [Path(path).name for path in glob(str(root / "*.png"))],
            )
            self.assertEqual(
                [record.path.name for record in sorted_index.records],
                sorted(path.name for path in root.glob("*.png")),
            )

    def test_rng_preservation_isolates_plus_initialization(self):
        torch.manual_seed(7)
        expected = torch.rand(4)

        torch.manual_seed(7)
        with preserve_torch_rng_state():
            nn.Linear(128, 1024)
        observed = torch.rand(4)

        self.assertTrue(torch.equal(expected, observed))

    def test_assignment_metrics_recognize_perfect_bijection(self):
        counts = np.eye(26, dtype=np.int64) * 10
        metrics = _assignment_metrics(counts)

        self.assertEqual(metrics["oracle_one_to_one_accuracy"], 1.0)
        self.assertAlmostEqual(metrics["macro_atom_purity"], 1.0)
        self.assertEqual(metrics["codebook_purity"], 1.0)
        self.assertEqual(metrics["active_codes"], 26)
        self.assertAlmostEqual(metrics["usage_perplexity"], 26.0)
        self.assertEqual(metrics["dominant_label_coverage"], 26)


if __name__ == "__main__":
    unittest.main()
