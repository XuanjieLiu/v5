"""Synthetic controls for the independent decoder probe."""
import unittest

import torch

from scripts.ibi_hex_transfer_probes import donor_indices, image_scores


class TestIbiHexTransferProbes(unittest.TestCase):
    def test_balanced_pairs_change_both_factors(self):
        s, c, a, b = donor_indices("cpu")
        for donor in (a, b):
            self.assertTrue(torch.equal(donor.sort().values, torch.arange(4096)))
            self.assertTrue(torch.all((s[donor] + c[donor]) % 2 != (s + c) % 2))
        self.assertTrue(torch.equal(c[a], c))
        self.assertTrue(torch.equal(s[b], s))
        self.assertTrue(torch.all(s[a] != s[b]))
        self.assertTrue(torch.all(c[a] != c[b]))
        combinations = torch.stack((s, c, s[a], c[b]), dim=1)
        self.assertEqual(len(combinations.unique(dim=0)), 4096)

    def test_matching_distinguishes_control_from_copying(self):
        s, c, a, b = donor_indices("cpu")
        templates = torch.eye(128)
        intended = templates[16 * s + c]
        correct = image_scores(intended, templates, s, c, swapped=True)
        self.assertEqual(correct["all"]["joint_accuracy"], 1.0)
        self.assertEqual(correct["all"]["target_template_mse"], 0.0)
        for group in ("odd", "even"):
            self.assertEqual(correct[group]["count"], 2048)
        copied_style_donor = image_scores(intended[b], templates, s, c, swapped=True)["all"]
        self.assertEqual(copied_style_donor["content_accuracy"], 0)
        self.assertEqual(copied_style_donor["color_accuracy"], 1)
        self.assertEqual(copied_style_donor["content_follows_style_donor"], 1)
        copied_content_donor = image_scores(intended[a], templates, s, c, swapped=True)["all"]
        self.assertEqual(copied_content_donor["content_accuracy"], 1)
        self.assertEqual(copied_content_donor["color_accuracy"], 0)
        self.assertEqual(copied_content_donor["color_follows_content_donor"], 1)
