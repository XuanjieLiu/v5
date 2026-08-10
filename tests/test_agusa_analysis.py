import unittest

import numpy as np

from scripts.analyze_agusa import hierarchical_bootstrap


class AGUSABootstrapTest(unittest.TestCase):
    def test_positive_paired_effect_has_positive_interval(self):
        differences = [np.full(32, 0.10), np.full(32, 0.08), np.full(32, 0.12)]

        result = hierarchical_bootstrap(differences, samples=500, seed=3)

        self.assertAlmostEqual(result["mean_difference"], 0.10)
        self.assertGreater(result["ci95_lower"], 0.0)
        self.assertEqual(result["n_seeds"], 3)


if __name__ == "__main__":
    unittest.main()
