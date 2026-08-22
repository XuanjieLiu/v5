import tempfile
import unittest
from pathlib import Path
from types import SimpleNamespace

import torch

from src.adapt import (
    addition_accuracy_metrics,
    build_teacher_addition_model,
    combine_ood_objective,
    configure_v3_adaptation,
    gather_page_triplet_values,
    load_adaptation_resume,
    ood_self_reconstruction_loss,
    predicted_image_reconstruction_loss,
    set_ood_adaptation_mode,
    set_source_replay_train_mode,
    should_update_ood_codebook,
)
from src.plus_model import AdditionModel, ContentPlusNet, IdentityProjector
from src.train import sample_page_addition_positions


class FakeV3:
    def __init__(self, content_dim=8, n_codes=5):
        self.content_dim = content_dim
        self.device = torch.device("cpu")
        self.model = SimpleNamespace(
            vq=SimpleNamespace(codebook=torch.randn(n_codes, content_dim))
        )


class TinyEncoder(torch.nn.Module):
    def __init__(self):
        super().__init__()
        self.cnn_1 = torch.nn.Sequential(torch.nn.Linear(4, 4), torch.nn.BatchNorm1d(4))
        self.cnn_2 = torch.nn.Linear(4, 4)
        self.linear_1 = torch.nn.Linear(4, 4)
        self.linear_c = torch.nn.Linear(4, 4)
        self.linear_s = torch.nn.Linear(4, 4)


class TinyV3Model(torch.nn.Module):
    def __init__(self):
        super().__init__()
        self.encoder = TinyEncoder()
        self.vq = torch.nn.Linear(4, 4, bias=False)
        self.decoder = torch.nn.Linear(4, 4)


class TrainableFakeV3:
    def __init__(self):
        self.model = TinyV3Model()
        self.device = torch.device("cpu")


class TinyConditionalDecoder(torch.nn.Module):
    def __init__(self):
        super().__init__()
        self.linear = torch.nn.Linear(6, 3)

    def forward(self, content, style):
        return self.linear(torch.cat([content, style], dim=-1))


class ReconstructionFakeV3:
    def __init__(self):
        self.model = SimpleNamespace(
            decoder=TinyConditionalDecoder(),
            vq=SimpleNamespace(codebook=torch.randn(5, 4)),
        )

    def reconstruct(self, content, style):
        return self.model.decoder(content, style)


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


class SRJAdaptationControlTest(unittest.TestCase):
    def _addition_model(self):
        return AdditionModel(
            IdentityProjector(4),
            ContentPlusNet(4, hidden_dim=8, hidden_layers=1),
        )

    def test_v3_scope_and_plus_trainability(self):
        v3 = TrainableFakeV3()
        addition = self._addition_model()
        v3_params, plus_params = configure_v3_adaptation(
            v3, addition, scope="content_path", train_plus=False
        )
        self.assertTrue(v3_params)
        self.assertFalse(plus_params)
        self.assertTrue(all(param.requires_grad for param in v3.model.encoder.linear_c.parameters()))
        self.assertFalse(any(param.requires_grad for param in v3.model.encoder.linear_s.parameters()))
        self.assertFalse(any(param.requires_grad for param in v3.model.decoder.parameters()))

        v3_params, plus_params = configure_v3_adaptation(
            v3, addition, scope="full_v3", train_plus=True
        )
        self.assertEqual(len(v3_params), len(list(v3.model.parameters())))
        self.assertEqual(len(plus_params), len(list(addition.parameters())))
        self.assertTrue(all(param.requires_grad for param in v3.model.decoder.parameters()))

    def test_source_and_ood_modes_isolate_batchnorm(self):
        v3 = TrainableFakeV3()
        addition = self._addition_model()
        set_source_replay_train_mode(v3, addition, train_plus=False)
        self.assertTrue(v3.model.encoder.cnn_1[1].training)
        self.assertFalse(addition.training)

        set_ood_adaptation_mode(
            v3, addition, train_plus=False, update_codebook=False
        )
        self.assertFalse(v3.model.encoder.cnn_1[1].training)
        self.assertFalse(v3.model.vq.training)

        set_ood_adaptation_mode(
            v3, addition, train_plus=False, update_codebook=True
        )
        self.assertFalse(v3.model.encoder.cnn_1[1].training)
        self.assertTrue(v3.model.vq.training)

    def test_ood_codebook_schedule(self):
        config = {
            "ood_update_codebook": True,
            "ood_codebook_update_start_step": 10,
            "ood_codebook_update_interval": 5,
        }
        self.assertFalse(should_update_ood_codebook(config, 9))
        self.assertTrue(should_update_ood_codebook(config, 10))
        self.assertFalse(should_update_ood_codebook(config, 11))
        self.assertTrue(should_update_ood_codebook(config, 15))
        config["ood_update_codebook"] = False
        self.assertFalse(should_update_ood_codebook(config, 10))

    def test_adaptation_resume_restores_both_models_and_step(self):
        with tempfile.TemporaryDirectory() as temp_dir:
            v3 = TrainableFakeV3()
            addition = self._addition_model()
            v3_params, plus_params = configure_v3_adaptation(
                v3, addition, scope="full_v3", train_plus=True
            )
            optimizer = torch.optim.AdamW(
                [
                    {"params": v3_params, "lr": 1e-3},
                    {"params": plus_params, "lr": 1e-4},
                ]
            )
            for param in v3.model.parameters():
                param.data.fill_(0.25)
            for param in addition.parameters():
                param.data.fill_(0.5)
            checkpoint_path = Path(temp_dir) / "resume.pt"
            torch.save(
                {
                    "step": 17,
                    "v3_model": v3.model.state_dict(),
                    "addition_model": addition.state_dict(),
                    "optimizer": optimizer.state_dict(),
                },
                checkpoint_path,
            )
            for param in v3.model.parameters():
                param.data.zero_()
            for param in addition.parameters():
                param.data.zero_()

            state = load_adaptation_resume(
                checkpoint_path,
                v3=v3,
                addition_model=addition,
                optimizer=optimizer,
                resume_optimizer=True,
            )

            self.assertEqual(state["step"], 17)
            self.assertTrue(all(torch.all(param == 0.25) for param in v3.model.parameters()))
            self.assertTrue(all(torch.all(param == 0.5) for param in addition.parameters()))


class AGUSAReconstructionTest(unittest.TestCase):
    def test_zero_reconstruction_weights_preserve_pred_only_objective(self):
        arithmetic = torch.tensor(1.25, requires_grad=True)
        self_recon = torch.tensor(9.0, requires_grad=True)
        predimg_recon = torch.tensor(11.0, requires_grad=True)

        combined = combine_ood_objective(
            arithmetic,
            self_recon,
            predimg_recon,
            self_recon_weight=0.0,
            predicted_image_recon_weight=0.0,
        )

        self.assertTrue(torch.equal(combined, arithmetic))
        combined.backward()
        self.assertEqual(float(arithmetic.grad), 1.0)
        self.assertEqual(float(self_recon.grad), 0.0)
        self.assertEqual(float(predimg_recon.grad), 0.0)

    def test_sampled_positions_gather_matching_targets(self):
        labels = torch.tensor([[2, 0, 1], [1, 2, 0]])
        triplets = torch.tensor([[0, 1, 1], [1, 1, 2]])
        with torch.random.fork_rng():
            torch.manual_seed(7)
            sampled, positions = sample_page_addition_positions(
                content_labels=labels,
                triplets=triplets,
                triplets_per_page=4,
            )
        gathered = gather_page_triplet_values(labels, positions)
        self.assertTrue(torch.equal(gathered, sampled))

    def test_self_reconstruction_only_updates_content_input(self):
        v3 = ReconstructionFakeV3()
        content = torch.randn(2, 3, 4, requires_grad=True)
        style = torch.randn(2, 3, 2, requires_grad=True)
        target = torch.randn(2, 3, 3)

        loss = ood_self_reconstruction_loss(v3, content, style, target)
        loss.backward()

        self.assertGreater(float(content.grad.abs().sum()), 0.0)
        self.assertIsNone(style.grad)
        self.assertTrue(all(param.grad is None for param in v3.model.decoder.parameters()))
        self.assertTrue(all(param.requires_grad for param in v3.model.decoder.parameters()))

    def test_predicted_image_reconstruction_only_updates_prediction_input(self):
        v3 = ReconstructionFakeV3()
        prediction = torch.randn(5, 4, requires_grad=True)
        target_style = torch.randn(5, 2, requires_grad=True)
        target_images = torch.randn(5, 3)

        loss = predicted_image_reconstruction_loss(
            v3, prediction, target_style, target_images
        )
        loss.backward()

        self.assertGreater(float(prediction.grad.abs().sum()), 0.0)
        self.assertIsNone(target_style.grad)
        self.assertTrue(all(param.grad is None for param in v3.model.decoder.parameters()))

    def test_predicted_image_gradient_crosses_frozen_code_logits_teacher(self):
        v3 = ReconstructionFakeV3()
        addition = AdditionModel(
            IdentityProjector(4),
            ContentPlusNet(4, hidden_dim=8, hidden_layers=1, output_dim=5),
            prediction_mode="code_logits",
        )
        for param in addition.parameters():
            param.requires_grad_(False)
        left = torch.randn(6, 4, requires_grad=True)
        right = torch.randn(6, 4, requires_grad=True)
        _, pred_vq, _, _ = addition.plus_content(v3, left, right)

        loss = predicted_image_reconstruction_loss(
            v3,
            pred_vq,
            torch.randn(6, 2, requires_grad=True),
            torch.randn(6, 3),
        )
        loss.backward()

        self.assertGreater(float(left.grad.abs().sum()), 0.0)
        self.assertGreater(float(right.grad.abs().sum()), 0.0)
        self.assertTrue(all(param.grad is None for param in addition.parameters()))

    def test_addition_accuracy_reports_current_and_fixed_mappings(self):
        metrics = addition_accuracy_metrics(
            pred_indices=torch.tensor([4, 2, 1, 4]),
            target_indices=torch.tensor([4, 3, 1, 0]),
            target_numbers=torch.tensor([7, 8, 9, 7]),
            current_code_to_label={1: 9, 2: 8, 4: 7},
            fixed_code_to_label={1: 8, 2: 9, 4: 6},
        )

        self.assertEqual(metrics["number_correct"], 4)
        self.assertEqual(metrics["fixed_number_correct"], 0)
        self.assertEqual(metrics["exact_code_correct"], 2)
        self.assertEqual(metrics["count"], 4)


if __name__ == "__main__":
    unittest.main()
