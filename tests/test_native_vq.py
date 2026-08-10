import unittest
import json
import tempfile
from pathlib import Path
from types import SimpleNamespace

import torch

from src.plus_model import AdditionModel, ContentPlusNet, NativeVQProjector
from src.train import resolve_v3_checkpoint


class FakeNativeV3:
    def __init__(self, codebook):
        self.model = SimpleNamespace(vq=SimpleNamespace(codebook=codebook))

    def quantize_native_prediction(
        self, prediction, freeze_codebook=True, ema_update_weight=None
    ):
        distances = torch.sum(
            (prediction.unsqueeze(-2) - self.model.vq.codebook) ** 2, dim=-1
        )
        indices = distances.argmin(dim=-1)
        hard = self.model.vq.codebook[indices]
        quantized = prediction + (hard - prediction).detach()
        commit = torch.nn.functional.mse_loss(prediction, hard.detach())
        return quantized, indices, commit


class NativeVQAdditionTest(unittest.TestCase):
    def test_small_plus_net_operates_and_backpropagates_in_native_dimension(self):
        codebook = torch.tensor(
            [[0.0, 0.0, 0.0, 0.0], [1.0, 0.0, 0.0, 0.0]]
        )
        v3 = FakeNativeV3(codebook)
        model = AdditionModel(
            NativeVQProjector(4),
            ContentPlusNet(content_dim=4, hidden_dim=64, hidden_layers=2),
        )
        left = torch.randn(3, 4, requires_grad=True)
        right = torch.randn(3, 4, requires_grad=True)

        raw, quantized, indices, commit = model.plus_content(v3, left, right)

        self.assertTrue(model.uses_native_vq)
        self.assertEqual(tuple(raw.shape), (3, 4))
        self.assertEqual(tuple(quantized.shape), (3, 4))
        self.assertEqual(tuple(indices.shape), (3,))
        (quantized.square().mean() + 0.1 * commit).backward()
        self.assertGreater(float(left.grad.abs().sum()), 0.0)
        self.assertGreater(float(right.grad.abs().sum()), 0.0)

    def test_best_checkpoint_alias_uses_run_metadata(self):
        with tempfile.TemporaryDirectory() as temp_dir:
            run_dir = Path(temp_dir)
            config_path = run_dir / "config.yaml"
            checkpoint_path = run_dir / "cp_best_macro_atom_purity_epoch9.pt"
            config_path.write_text("model_config: {}\n", encoding="utf-8")
            checkpoint_path.touch()
            (run_dir / "best_macro_atom_purity.json").write_text(
                json.dumps({"checkpoint": checkpoint_path.name}), encoding="utf-8"
            )

            resolved_config, resolved_checkpoint = resolve_v3_checkpoint(
                config_path, "best"
            )

            self.assertEqual(resolved_config, config_path.resolve())
            self.assertEqual(resolved_checkpoint, checkpoint_path.resolve())


if __name__ == "__main__":
    unittest.main()
