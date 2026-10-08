import unittest
from types import SimpleNamespace

import torch
import torch.nn.functional as F

from src.eval import evaluate_label_majority_code_arithmetic
from src.plus_model import (
    AdditionModel, AdditivePlusNet, ContentPlusNet,
    FixedRandomCodebookProjector, arithmetic_codebook,
)
from src.v3_wrapper import FrozenV3
from src.train import build_projector


def toy_v3(projection, codebook):
    v3 = object.__new__(FrozenV3)
    v3.trainable = False
    v3.freeze_codebook = True
    v3.device = torch.device("cpu")
    v3.random_codebook_projection = projection
    v3.model = SimpleNamespace(vq=SimpleNamespace(codebook=codebook))
    return v3


class ProjectedCodeReconTest(unittest.TestCase):
    def test_seed_buffer_and_reload(self):
        torch.manual_seed(15)
        before = torch.get_rng_state().clone()
        p = FixedRandomCodebookProjector(512, 8, 4)
        self.assertTrue(torch.equal(before, torch.get_rng_state()))
        self.assertEqual(list(p.parameters()), [])
        q = FixedRandomCodebookProjector(512, 8, 99)
        q.load_state_dict(p.state_dict())
        self.assertTrue(torch.equal(p.matrix, q.matrix))
        self.assertTrue(torch.equal(p.matrix, FixedRandomCodebookProjector(512, 8, 4).matrix))
        self.assertFalse(p.matrix.requires_grad)

    def test_projection_precedes_image_vq(self):
        p = FixedRandomCodebookProjector(2, 1)
        p.matrix.copy_(torch.tensor([[1.0], [0.0]]))
        source = torch.tensor([[0., 0.], [2., 10.]])
        v3 = toy_v3(p, source)
        raw = torch.tensor([[[0., 9.]]])
        self.assertEqual(int((raw.unsqueeze(-2) - source).square().sum(-1).argmin(-1)), 1)
        v3.encode_triplet = lambda images: (raw, torch.ones(1, 1, 1))
        _, _, quantized, ids, _ = v3.encode_and_quantize(torch.empty(1))
        self.assertEqual(int(ids), 0)
        self.assertEqual(quantized.shape, (1, 1, 1))
        v3.model.decode = lambda content, style: content
        self.assertTrue(torch.equal(v3.reconstruct(quantized, torch.empty(1)), source[ids]))
        with self.assertRaises(ValueError):
            v3.quantize_content(raw, freeze_codebook=False)

    def test_low_dimensional_loss_and_gradients(self):
        p = FixedRandomCodebookProjector(512, 8)
        v3 = toy_v3(p, torch.randn(16, 512))
        model = AdditionModel(p, ContentPlusNet(8, 32, 2))
        initial = p.matrix.clone()
        codes = arithmetic_codebook(v3)
        raw, quantized, ids, commit = model.plus_content(v3, codes[:4], codes[4:8])
        self.assertEqual(raw.shape, (4, 8))
        self.assertTrue(torch.allclose(quantized, codes[ids], atol=1e-6))
        self.assertTrue(torch.allclose(commit, F.mse_loss(raw, codes[ids])))
        opt = torch.optim.Adam(model.parameters(), lr=1e-3)
        (F.mse_loss(quantized, codes[8:12]) + .1 * commit).backward()
        self.assertGreater(sum(float(x.grad.abs().sum()) for x in model.parameters()), 0)
        opt.step()
        self.assertTrue(torch.equal(initial, p.matrix))
        self.assertIsNone(p.matrix.grad)

    def test_lmca_uses_projected_atoms(self):
        p = FixedRandomCodebookProjector(2, 1)
        p.matrix.copy_(torch.tensor([[1.0], [0.0]]))
        v3 = toy_v3(p, torch.tensor([[0., 100.], [1., 20.], [2., -5.]]))
        model = AdditionModel(p, AdditivePlusNet(1, False, False))
        metrics = evaluate_label_majority_code_arithmetic(
            addition_model=model, v3_wrapper=v3,
            triplets=[(a, b, a+b) for a in range(3) for b in range(3-a)],
            label_to_code={0: 0, 1: 1, 2: 2},
        )
        self.assertEqual(metrics["label_majority_code_accuracy"], 1.)

    def test_invalid_joint_configuration_is_rejected(self):
        with self.assertRaises(ValueError):
            build_projector({"operation_space": "fixed_random", "content_dim": 512,
                             "operation_dim": 8, "train_v3": True}, None)


if __name__ == "__main__":
    unittest.main()
