import unittest
from unittest.mock import patch

import torch
from torch.utils.data import TensorDataset

from src.data import make_triplet_loader


class TripletBatchingTest(unittest.TestCase):
    def loader(self, count=136, **kwargs):
        dataset = TensorDataset(torch.arange(count))
        with patch("src.data.AdditionTripletDataset", return_value=dataset):
            return make_triplet_loader([], ".", {}, batch_size=64, **kwargs)

    def test_default_preserves_tail_and_all_samples(self):
        batches = list(self.loader())
        self.assertEqual([len(batch[0]) for batch in batches], [64, 64, 8])
        self.assertTrue(torch.equal(torch.cat([b[0] for b in batches]), torch.arange(136)))

    def test_drop_last_keeps_full_batches_and_reshuffles(self):
        loader = self.loader(
            drop_last=True, shuffle=True, generator=torch.Generator().manual_seed(0)
        )
        self.assertEqual(len(loader), 2)
        seen, orders = set(), []
        for _ in range(10):
            batches = list(loader)
            self.assertEqual([len(batch[0]) for batch in batches], [64, 64])
            order = torch.cat([b[0] for b in batches]).tolist()
            self.assertEqual(len(set(order)), 128)
            orders.append(order)
            seen.update(order)
        self.assertNotEqual(orders[0], orders[1])
        self.assertEqual(seen, set(range(136)))

    def test_evaluation_retains_all_sixteen_samples_per_pair(self):
        batches = list(self.loader(count=136 * 16))
        self.assertEqual(sum(len(batch[0]) for batch in batches), 2176)

    def test_drop_last_rejects_empty_loader(self):
        with self.assertRaisesRegex(ValueError, "produce no triplet batches"):
            self.loader(count=63, drop_last=True)
        self.assertEqual(len(self.loader(count=64, drop_last=True)), 1)


if __name__ == "__main__":
    unittest.main()
