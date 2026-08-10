import tempfile
import unittest
from pathlib import Path
from types import SimpleNamespace

import torch

from src.adapt import build_teacher_addition_model
from src.plus_model import AdditionModel, ContentPlusNet, IdentityProjector


class FakeV3:
    def __init__(self, content_dim=8, n_codes=5):
        self.content_dim = content_dim
        self.device = torch.device("cpu")
        self.model = SimpleNamespace(
            vq=SimpleNamespace(codebook=torch.randn(n_codes, content_dim))
        )


class AGUSATeacherCompatibilityTest(unittest.TestCase):
    def _write_checkpoint(self, path: Path, content_dim: int = 8):
        config = {
            "content_dim": content_dim,
            "operation_space": "identity",
            "plus_operator": "mlp",
            "plus_hidden_dim": 16,
            "plus_hidden_layers": 2,
            "prediction_mode": "code_logits",
        }
        model = AdditionModel(
            IdentityProjector(content_dim),
            ContentPlusNet(content_dim, 16, 2, output_dim=5),
            prediction_mode="code_logits",
        )
        torch.save(
            {
                "step": 20,
                "config": config,
                "addition_model": model.state_dict(),
                "eval_metrics": {"number_accuracy": 0.7, "code_accuracy": 0.6},
            },
            path,
        )

    def test_matching_teacher_loads_frozen(self):
        with tempfile.TemporaryDirectory() as temp_dir:
            checkpoint = Path(temp_dir) / "teacher.pt"
            self._write_checkpoint(checkpoint)

            model, config, metadata = build_teacher_addition_model(FakeV3(), checkpoint)

            self.assertEqual(config["content_dim"], 8)
            self.assertEqual(metadata["step"], 20)
            self.assertEqual(metadata["eval_number_accuracy"], 0.7)
            self.assertEqual(metadata["eval_code_accuracy"], 0.6)
            self.assertTrue(all(not param.requires_grad for param in model.parameters()))

    def test_content_dimension_mismatch_is_rejected(self):
        with tempfile.TemporaryDirectory() as temp_dir:
            checkpoint = Path(temp_dir) / "teacher.pt"
            self._write_checkpoint(checkpoint, content_dim=8)

            with self.assertRaisesRegex(ValueError, "does not match"):
                build_teacher_addition_model(FakeV3(content_dim=4), checkpoint)


if __name__ == "__main__":
    unittest.main()
