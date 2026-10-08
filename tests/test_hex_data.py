from __future__ import annotations

import tempfile
import unittest
from pathlib import Path

from PIL import Image

from scripts.generate_hex_datasets import (
    OOD_STYLES,
    arithmetic_triplets,
    build_ood_specs,
)
from src.adapt import _mlccr_fields
from src.data import (
    UppercasePageIndex,
    enumerate_int_triplets,
    make_number_letter_map,
    normalize_content_symbols,
)
from src.eval import (
    _empty_eval_accumulators,
    _finalize_eval,
    majority_label_code_consistency_metrics,
)


HEX = "0123456789abcdef"


class HexDataTest(unittest.TestCase):
    def test_hex_number_mapping_and_no_carry_table(self):
        self.assertEqual(normalize_content_symbols(HEX), HEX)
        self.assertEqual(make_number_letter_map(0, 15, HEX)[15], "f")
        self.assertEqual(arithmetic_triplets(), [list(row) for row in enumerate_int_triplets(0, 15)])
        self.assertEqual(len(arithmetic_triplets()), 136)
        self.assertIn([0, 15, 15], arithmetic_triplets())
        self.assertIn([15, 0, 15], arithmetic_triplets())
        self.assertNotIn([15, 1, 16], arithmetic_triplets())

    def test_hex_page_index_uses_manifest_alphabet_order(self):
        with tempfile.TemporaryDirectory() as temp_dir:
            root = Path(temp_dir)
            text = "f0123456789abcde"
            Image.new("RGB", (512, 48), color=(245, 245, 245)).save(
                root / f"{text}_black.png"
            )
            index = UppercasePageIndex(root, content_symbols=HEX)
            fragments, labels = index.load_all_fragments()
            self.assertEqual(tuple(fragments.shape), (16, 3, 48, 32))
            self.assertEqual(labels.tolist(), [int(symbol, 16) for symbol in text])

    def test_ood_specs_are_balanced_and_split_disjoint(self):
        counts = {"adapt": 2, "val": 1, "test": 2}
        specs = build_ood_specs(101, 202, counts)
        self.assertEqual(len(specs), len(OOD_STYLES) * sum(counts.values()))
        paths = [entry["path"] for entry in specs]
        self.assertEqual(len(paths), len(set(paths)))
        for style in OOD_STYLES:
            for split, expected in counts.items():
                observed = sum(
                    entry["style"] == style and entry["split"] == split
                    for entry in specs
                )
                self.assertEqual(observed, expected)
        self.assertTrue(all(set(entry["text"]) == set(HEX) for entry in specs))

    def test_eval_matrix_size_is_configurable(self):
        acc = _empty_eval_accumulators(number_count=16)
        acc["total"] = 1
        acc["heatmap_total"][1, 2] = 1
        acc["heatmap_correct"][1, 2] = 1
        result = _finalize_eval(acc)
        self.assertEqual(result["heatmap"].shape, (16, 16))
        self.assertEqual(result["confusion"].shape, (16, 16))
        self.assertEqual(result["heatmap"][1, 2], 1.0)


    def test_k16_adaptation_mlccr_fields_are_dynamic(self):
        mapping = {label: label for label in range(16)}
        metrics = majority_label_code_consistency_metrics(
            label_to_code=mapping,
            code_to_label=mapping,
            label_counts=(16, 16),
        )
        fields = _mlccr_fields(metrics, 16, 16)
        self.assertEqual(fields["mlccr_16"], 1.0)
        self.assertEqual(fields["mlccr_operation"], 1.0)
        self.assertEqual(fields["mlccr_all"], 1.0)
        self.assertNotIn("mlccr_21", fields)


if __name__ == "__main__":
    unittest.main()
