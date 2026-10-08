import json
import tempfile
import unittest
from pathlib import Path
from types import SimpleNamespace

import torch

from src.visualize import prune_triplet_grids, save_triplet_grid


class TrainVisualMappingTest(unittest.TestCase):
    def test_annotation_uses_prediction_atom_not_target_label(self):
        class V3:
            device = torch.device("cpu")

            def encode_and_quantize(self, images):
                shape = (*images.shape[:2], 4)
                return None, torch.zeros(shape), torch.zeros(shape), None, None

            def decode_for_vis(self, code, style):
                return torch.zeros(code.shape[0], 1, 3, 8, 8)

        class Addition:
            uses_native_vq = False

            def plus_content(self, v3, a, b):
                return a, a, torch.full((len(a),), 2), torch.tensor(0.)

        sample = {"images": torch.zeros(3, 3, 8, 8), "numbers": torch.tensor([1, 2, 3])}
        with tempfile.TemporaryDirectory() as tmp:
            path = Path(tmp) / "grid.png"
            save_triplet_grid(Addition(), V3(), SimpleNamespace(dataset=[sample]),
                              path, 1, 0, 2000, code_to_number={2: 7})
            row = json.loads(path.with_suffix(".json").read_text())["examples"][0]
            self.assertEqual(row["predicted_code"], 2)
            self.assertEqual(row["mapped_number"], 7)
            self.assertEqual(row["numbers"][-1], 3)

    def test_pruning_preserves_best_and_removes_matching_sidecars(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            for tag in ("step_2000", "step_4000", "best_1_step_2000"):
                for extension in ("png", "json"):
                    (root / f"triplet_grid_{tag}.{extension}").touch()
            prune_triplet_grids(root, 1)
            self.assertFalse((root / "triplet_grid_step_2000.json").exists())
            self.assertTrue((root / "triplet_grid_step_4000.png").exists())
            self.assertTrue((root / "triplet_grid_best_1_step_2000.png").exists())
