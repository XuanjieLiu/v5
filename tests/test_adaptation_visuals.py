import unittest

import numpy as np

from src.adaptation_visuals import (
    adaptation_visual_tag,
    confusion_matching_rate,
    should_write_periodic_visual,
)


class AdaptationVisualScheduleTest(unittest.TestCase):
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
