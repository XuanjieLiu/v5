import tempfile
import unittest
from pathlib import Path

from PIL import Image

from src.data import STYLE_NAMES, UppercasePageIndex, V3PageDataset, ordered_style_names


class OODStyleLoaderTest(unittest.TestCase):
    def test_old_style_indices_stay_stable_and_ood_styles_are_appended(self):
        styles = ordered_style_names(["pink", "black", "cyan"])

        self.assertEqual(styles[: len(STYLE_NAMES)], STYLE_NAMES)
        self.assertEqual(styles[len(STYLE_NAMES) :], ["cyan", "pink"])

    def test_page_dataset_accepts_unseen_style(self):
        with tempfile.TemporaryDirectory() as temp_dir:
            path = Path(temp_dir) / f"ABCDEFGHIJKLMNOPQRSTUVWXYZ_pink.png"
            Image.new("RGB", (26 * 32, 48), "white").save(path)

            page_index = UppercasePageIndex(temp_dir)
            dataset = V3PageDataset(temp_dir, n_fragments=26, deterministic=True)
            item = dataset[0]

            self.assertEqual(page_index.style_to_idx["pink"], len(STYLE_NAMES))
            self.assertTrue((item["style_labels"] == len(STYLE_NAMES)).all())
            self.assertEqual(item["style_name"], "pink")


if __name__ == "__main__":
    unittest.main()
