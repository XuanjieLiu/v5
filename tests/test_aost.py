import json
import unittest
from pathlib import Path
from tempfile import TemporaryDirectory

import numpy as np
import torch
from torch import nn

from src.data import enumerate_int_triplets
from src.eval import evaluate_canonical_arithmetic_table, target_vq_cross_entropy
from src.train import (
    canonical_fixed_codes,
    load_canonical_code_mapping,
    update_canonical_gate_streak,
)
from src.v3_diagnostics import hungarian_code_assignment


class _PerfectTwoCodeAdder(nn.Module):
    prediction_mode = "code_logits"

    def plus_content(
        self,
        v3_wrapper,
        left_content,
        right_content,
        freeze_codebook=True,
    ):
        left = left_content.argmax(dim=-1)
        right = right_content.argmax(dim=-1)
        targets = left + right
        logits = torch.zeros(left.size(0), 2, device=left.device)
        logits.scatter_(1, targets[:, None], 10.0)
        indices = logits.argmax(dim=-1)
        codebook = v3_wrapper.model.vq.codebook
        hard = codebook[indices]
        return logits, hard, indices, torch.zeros((), device=left.device)

    def codebook_logits(self, v3_wrapper, raw_content, temperature=1.0):
        return raw_content / float(temperature)


class AOSTTest(unittest.TestCase):
    def test_hungarian_mapping_is_global_bijection(self):
        counts = np.array(
            [
                [8, 9, 0],
                [7, 0, 0],
                [0, 0, 10],
            ],
            dtype=np.int64,
        )
        assignment = hungarian_code_assignment(counts)

        self.assertEqual(assignment["label_to_code"], {"0": 1, "1": 0, "2": 2})
        self.assertEqual(set(assignment["label_to_code"].values()), {0, 1, 2})
        self.assertEqual(assignment["matched_count"], 26)

    def test_canonical_mapping_loader_rejects_non_bijection(self):
        with TemporaryDirectory() as temp_dir:
            path = Path(temp_dir) / "mapping.json"
            path.write_text(
                json.dumps(
                    {
                        "label_to_code": {"0": 0, "1": 0},
                        "source_v3_checkpoint_sha256": "abc",
                    }
                ),
                encoding="utf-8",
            )
            with self.assertRaisesRegex(ValueError, "bijection"):
                load_canonical_code_mapping(
                    path,
                    n_codes=2,
                    expected_v3_sha256="abc",
                )

    def test_canonical_fixed_codes_use_label_mapping_for_all_three_terms(self):
        codebook = torch.tensor([[1.0, 0.0], [0.0, 1.0]])
        v3 = type(
            "V3Stub",
            (),
            {"model": type("Model", (), {"vq": type("VQ", (), {"codebook": codebook})()})()},
        )()
        fixed = canonical_fixed_codes(
            triplets=[(0, 1, 1)],
            label_to_code={0: 1, 1: 0},
            v3=v3,
        )

        self.assertEqual(fixed["target_indices"].tolist(), [[1, 0, 0]])
        self.assertTrue(
            torch.equal(
                fixed["content_vq"],
                torch.tensor([[[0.0, 1.0], [1.0, 0.0], [1.0, 0.0]]]),
            )
        )

    def test_cata_requires_every_pair_to_be_correct(self):
        codebook = torch.eye(2)
        v3 = type(
            "V3Stub",
            (),
            {
                "device": torch.device("cpu"),
                "model": type(
                    "Model", (), {"vq": type("VQ", (), {"codebook": codebook})()}
                )(),
            },
        )()
        metrics = evaluate_canonical_arithmetic_table(
            addition_model=_PerfectTwoCodeAdder(),
            v3_wrapper=v3,
            triplets=enumerate_int_triplets(0, 1),
            label_to_code={0: 0, 1: 1},
        )

        self.assertEqual(metrics["canonical_table_count"], 3)
        self.assertEqual(metrics["canonical_table_accuracy"], 1.0)
        self.assertGreater(metrics["canonical_table_min_target_probability"], 0.99)

    def test_gate_requires_consecutive_passing_evaluations(self):
        passing = {
            "canonical_table_accuracy": 1.0,
            "canonical_table_min_target_probability": 0.995,
        }
        streak = 0
        for expected in (1, 2, 3, 4):
            streak, passed = update_canonical_gate_streak(
                passing,
                streak,
                required_accuracy=1.0,
                required_min_target_probability=0.99,
                required_streak=5,
            )
            self.assertEqual(streak, expected)
            self.assertFalse(passed)
        streak, passed = update_canonical_gate_streak(
            passing,
            streak,
            required_accuracy=1.0,
            required_min_target_probability=0.99,
            required_streak=5,
        )
        self.assertTrue(passed)

    def test_perceptual_ce_does_not_read_triplet_labels(self):
        logits = torch.tensor([[0.1, 2.0], [3.0, 0.2]])
        target_indices = torch.tensor([1, 0])
        target_content = torch.zeros(2, 2)
        v3 = type(
            "V3Stub",
            (),
            {
                "model": type(
                    "Model",
                    (),
                    {"vq": type("VQ", (), {"codebook": torch.eye(2)})()},
                )()
            },
        )()

        first = target_vq_cross_entropy(
            logits, target_content, target_indices, v3, mode="hard"
        )
        unrelated_labels = torch.tensor([[20, 20, 20], [0, 0, 0]])
        second = target_vq_cross_entropy(
            logits, target_content, target_indices, v3, mode="hard"
        )

        self.assertEqual(unrelated_labels.numel(), 6)
        self.assertTrue(torch.equal(first, second))


if __name__ == "__main__":
    unittest.main()
