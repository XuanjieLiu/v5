import tempfile
import unittest
from pathlib import Path
from types import SimpleNamespace

import numpy as np
import torch

from src.data import PageRecord
from src.posthoc import (
    OOD_STYLE_ORDER,
    build_reconstruction_manifest,
    evaluate_lmca_pairs,
    lmca_layout_mask,
    plot_lmca_pairs,
    plot_recognition_matrix,
    recognition_grid,
    source_count_matrix,
    validate_balanced_ood_counts,
)
from src.v3_diagnostics import hungarian_code_assignment


class _IdentityAdder:
    uses_native_vq = False

    def __init__(self):
        self.projector = SimpleNamespace(content_dim=26)

    def eval(self):
        return self

    def plus_content(self, v3, left, right, freeze_codebook=True):
        left_code = left.argmax(dim=-1)
        right_code = right.argmax(dim=-1)
        pred = left_code + right_code
        content = v3.model.vq.codebook[pred]
        return content, content, pred, torch.tensor(0.0)


class _FakeV3:
    def __init__(self):
        self.device = torch.device("cpu")
        self.model = SimpleNamespace(
            vq=SimpleNamespace(codebook=torch.eye(26))
        )


class PosthocStatisticsTest(unittest.TestCase):
    def test_recognition_grid_uses_count_weighted_overalls(self):
        total = np.full((26, 8), 256, dtype=np.int64)
        correct = np.zeros((26, 8), dtype=np.int64)
        correct[0, 0] = 256
        correct[1, :] = 128
        grid = recognition_grid(correct, total)

        self.assertEqual(grid.shape, (27, 9))
        self.assertAlmostEqual(grid[0, 8], 1 / 8)
        self.assertAlmostEqual(grid[26, 0], (256 + 128) / (26 * 256))
        self.assertAlmostEqual(grid[26, 8], correct.sum() / total.sum())
        self.assertEqual(validate_balanced_ood_counts(total, 256), 256)

    def test_unbalanced_ood_cells_are_rejected(self):
        total = np.full((26, 8), 256, dtype=np.int64)
        total[3, 2] = 255
        with self.assertRaisesRegex(ValueError, "same number"):
            validate_balanced_ood_counts(total)

    def test_lmca_keeps_all_ordered_pairs(self):
        rows, accuracy = evaluate_lmca_pairs(
            v3=_FakeV3(),
            addition_model=_IdentityAdder(),
            label_to_code={label: label for label in range(21)},
            code_to_label={code: code for code in range(26)},
        )
        pairs = {(row["a"], row["b"]) for row in rows}

        self.assertEqual(len(rows), 231)
        self.assertIn((1, 2), pairs)
        self.assertIn((2, 1), pairs)
        self.assertEqual(int(lmca_layout_mask().sum()), 231)
        self.assertEqual(accuracy, 1.0)

    def test_lmca_missing_mapping_is_wrong(self):
        rows, accuracy = evaluate_lmca_pairs(
            v3=_FakeV3(),
            addition_model=_IdentityAdder(),
            label_to_code={label: label for label in range(20)},
            code_to_label={code: code for code in range(26)},
        )
        self.assertLess(accuracy, 1.0)
        self.assertTrue(any(row["missing_mapping"] for row in rows))

    def test_checkpoint_specific_counts_produce_specific_hungarian_maps(self):
        first_counts = {str(code): {str(code): 10} for code in range(26)}
        second_counts = {str(code): {str(code): 10} for code in range(26)}
        second_counts["0"], second_counts["1"] = {"1": 10}, {"0": 10}
        first_assignment = hungarian_code_assignment(
            source_count_matrix({"counts": first_counts})
        )
        second_assignment = hungarian_code_assignment(
            source_count_matrix({"counts": second_counts})
        )
        self.assertNotEqual(
            first_assignment["code_to_label"], second_assignment["code_to_label"]
        )

    def test_reconstruction_manifest_has_one_sample_per_style_and_letter(self):
        records = []
        for style in OOD_STYLE_ORDER:
            for page in range(3):
                records.append(
                    PageRecord(
                        path=Path(f"/tmp/ABCDEFGHIJKLMNOPQRSTUVWXYZ_{style}_{page}.png"),
                        letters="ABCDEFGHIJKLMNOPQRSTUVWXYZ",
                        style=style,
                    )
                )
        page_index = SimpleNamespace(records=records, fragment_len=32)
        first = build_reconstruction_manifest(page_index, seed=20260827)
        second = build_reconstruction_manifest(page_index, seed=20260827)

        self.assertEqual(first, second)
        self.assertEqual(len(first), 208)
        self.assertEqual(
            {(row["letter"], row["style"]) for row in first},
            {
                (letter, style)
                for letter in "ABCDEFGHIJKLMNOPQRSTUVWXYZ"
                for style in OOD_STYLE_ORDER
            },
        )

    def test_plotters_create_readable_pngs(self):
        rows, _ = evaluate_lmca_pairs(
            v3=_FakeV3(),
            addition_model=_IdentityAdder(),
            label_to_code={label: label for label in range(21)},
            code_to_label={code: code for code in range(26)},
        )
        with tempfile.TemporaryDirectory() as temp_dir:
            recognition_path = Path(temp_dir) / "recognition.png"
            lmca_path = Path(temp_dir) / "lmca.png"
            plot_recognition_matrix(
                np.full((27, 9), 0.5), recognition_path, title="test"
            )
            plot_lmca_pairs(rows, lmca_path, title="test")
            self.assertGreater(recognition_path.stat().st_size, 10_000)
            self.assertGreater(lmca_path.stat().st_size, 10_000)


if __name__ == "__main__":
    unittest.main()
