import unittest
from pathlib import Path
from types import SimpleNamespace

import numpy as np
import torch

from src.adaptation_visuals import (
    adaptation_visual_tag,
    confusion_matching_rate,
    foreground_visual_metrics,
    should_write_periodic_visual,
)


class AdaptationVisualScheduleTest(unittest.TestCase):
    def test_foreground_metrics_match_input_and_detect_color_error(self):
        v3 = SimpleNamespace(v3_root=Path(__file__).resolve().parents[2] / "variance-versus-invariance")
        images = torch.ones(2, 2, 3, 12, 12)
        images[..., 3:9, 3:9] = -0.5
        exact = foreground_visual_metrics(v3, {"images": images, "reconstructions": images.clone()}, ["first", "second"])
        self.assertEqual(exact["foreground_rgb_mae"], 0)
        self.assertEqual(exact["foreground_chroma_rmse"], 0)
        self.assertEqual(exact["foreground_valid_count"], 4)
        prediction = images.clone()
        prediction[:, :, 0, 3:9, 3:9] += .5
        changed = foreground_visual_metrics(v3, {"images": images, "reconstructions": prediction}, ["first", "second"])
        self.assertGreater(changed["foreground_rgb_mae"], 0)
        self.assertGreater(changed["foreground_chroma_rmse"], 0)
        self.assertEqual(changed["per_style"]["first"]["foreground_valid_count"], 2)
        empty = foreground_visual_metrics(v3, {"images": torch.ones_like(images), "reconstructions": prediction}, ["first", "second"])
        self.assertEqual(empty["foreground_valid_count"], 0)
        self.assertTrue(np.isnan(empty["foreground_rgb_mae"]))

    def test_tags_are_explicit_and_step_stable(self):
        self.assertEqual(
            adaptation_visual_tag(kind="baseline"),
            "baseline",
        )
        self.assertEqual(
            adaptation_visual_tag(kind="periodic", step=2000),
            "step_00002000",
        )
        self.assertEqual(
            adaptation_visual_tag(kind="best", step=10000),
            "best_step_00010000",
        )

    def test_periodic_schedule_includes_final_step(self):
        self.assertFalse(
            should_write_periodic_visual(1, interval=2000, max_steps=10000)
        )
        self.assertTrue(
            should_write_periodic_visual(2000, interval=2000, max_steps=10000)
        )
        self.assertTrue(
            should_write_periodic_visual(9500, interval=2000, max_steps=9500)
        )
        self.assertFalse(
            should_write_periodic_visual(2000, interval=0, max_steps=10000)
        )

    def test_matching_rate_is_diagonal_fraction(self):
        self.assertEqual(confusion_matching_rate(np.eye(4, dtype=int)), 1.0)
        confusion = np.asarray([[3, 1], [2, 2]])
        self.assertAlmostEqual(confusion_matching_rate(confusion), 5 / 8)

    def test_matching_rate_requires_square_matrix(self):
        with self.assertRaises(ValueError):
            confusion_matching_rate(np.zeros((2, 3), dtype=int))


if __name__ == "__main__":
    unittest.main()
