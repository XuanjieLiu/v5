import unittest
from types import SimpleNamespace
from unittest.mock import patch

import torch

from src.finetune_v3 import resolve_finetune_config
from src.pipelines.frozen_operator import build_finetune_teacher, frozen_operator_loss
from src.pipelines.catalog import describe_pipeline
from src.v3_wrapper import load_yaml


class ToyTeacher(torch.nn.Module):
    prediction_mode = "content"

    def __init__(self):
        super().__init__()
        self.weight = torch.nn.Parameter(torch.tensor(2.), requires_grad=False)

    def plus_content(self, v3, a, b, *, freeze_codebook):
        assert freeze_codebook
        pred = self.weight * a + b
        hard = pred.round()
        vq = pred + (hard - pred).detach()
        return pred, vq, torch.zeros(len(a), dtype=torch.long), (pred-hard.detach()).square().mean()


class FrozenOperatorFineTuneTest(unittest.TestCase):
    def setUp(self):
        self.config = dict(plus_loss_weight=.01, target_grad_weight=1.)
        self.teacher = ToyTeacher()

    def test_directional_gradient_boundaries(self):
        codes = torch.tensor([[[1.1, 2.1], [2.2, 3.2], [8.3, 9.3]]], requires_grad=True)
        losses, _ = frozen_operator_loss(None, self.teacher, codes, self.config)
        pred = torch.autograd.grad(losses["pred_direction_loss"], codes, retain_graph=True)[0]
        target = torch.autograd.grad(losses["target_direction_loss"], codes, retain_graph=True)[0]
        self.assertGreater(pred[:, :2].abs().sum(), 0)
        self.assertEqual(pred[:, 2].abs().sum(), 0)
        self.assertEqual(target[:, :2].abs().sum(), 0)
        self.assertGreater(target[:, 2].abs().sum(), 0)
        losses["weighted_arithmetic_loss"].backward()
        self.assertIsNone(self.teacher.weight.grad)

    def test_zero_weight_preserves_baseline_gradient(self):
        codes = torch.randn(4, 3, 2, requires_grad=True)
        baseline = codes.square().mean()
        expected = torch.autograd.grad(baseline, codes, retain_graph=True)[0]
        losses, _ = frozen_operator_loss(None, self.teacher, codes, {**self.config, "plus_loss_weight": 0})
        total = baseline + losses["weighted_arithmetic_loss"]
        self.assertTrue(torch.equal(total, baseline))
        actual = torch.autograd.grad(total, codes)[0]
        self.assertTrue(torch.equal(expected, actual))

    def test_target_off_and_no_prediction_commit_in_total(self):
        codes = torch.randn(4, 3, 2, requires_grad=True)
        losses, _ = frozen_operator_loss(None, self.teacher, codes, {**self.config, "target_grad_weight": 0})
        self.assertEqual(float(losses["target_direction_loss"]), 0)
        self.assertTrue(torch.equal(losses["weighted_arithmetic_loss"], losses["pred_direction_loss"]))
        self.assertTrue(torch.equal(losses["pred_mse_loss"], losses["target_mse_loss"]))

    def test_code_shape_is_triplets(self):
        with self.assertRaises(ValueError):
            frozen_operator_loss(None, self.teacher, torch.randn(4, 16, 2), self.config)

    def test_image_ema_moves_atoms_but_prediction_and_eval_do_not(self):
        from vector_quantize_pytorch import VectorQuantize
        from src.plus_model import AdditionModel, ContentPlusNet, IdentityProjector

        torch.manual_seed(31)
        vq = VectorQuantize(dim=2, codebook_size=4, decay=.9, rotation_trick=False,
                            ema_update=True, kmeans_init=False).requires_grad_(False)
        teacher = AdditionModel(IdentityProjector(2), ContentPlusNet(2, 8, 1)).requires_grad_(False)
        wrapper = SimpleNamespace(quantize_content=vq)
        raw = torch.randn(32, 3, 2, requires_grad=True)
        vq.train()
        initial = vq.codebook.clone()
        codes, _, _ = vq(raw, freeze_codebook=False)
        self.assertFalse(torch.equal(vq.codebook, initial))
        before_prediction = {k: v.clone() for k, v in vq.state_dict().items()}
        losses, indices = frozen_operator_loss(wrapper, teacher, codes, self.config)
        raw_prediction = teacher.plus_net(codes[:, 0], codes[:, 1])
        expected_indices = (raw_prediction[:, None] - vq.codebook[None]).square().sum(-1).argmin(-1)
        self.assertTrue(torch.equal(indices, expected_indices))
        pred_grad = torch.autograd.grad(losses["pred_direction_loss"], raw, retain_graph=True)[0]
        target_grad = torch.autograd.grad(losses["target_direction_loss"], raw, retain_graph=True)[0]
        self.assertGreater(pred_grad[:, :2].norm(), 0)
        self.assertEqual(pred_grad[:, 2].norm(), 0)
        self.assertGreater(target_grad[:, 2].norm(), 0)
        self.assertEqual(target_grad[:, :2].norm(), 0)
        losses["weighted_arithmetic_loss"].backward()
        self.assertTrue(all(p.grad is None for p in teacher.parameters()))
        vq.eval()
        with torch.no_grad():
            vq(raw, freeze_codebook=True)
        for key, value in vq.state_dict().items():
            self.assertTrue(torch.equal(value, before_prediction[key]), key)

    def test_config_is_explicit_and_conservative(self):
        base = load_yaml("configs/hex_rank2_v3only_ood_randomtriplet_structure0_1ppstyle_10k.yaml")
        config = {**base, **self.config, "adaptation_mode": "v3_frozen_operator_ood", "source_plus_checkpoint": "x.pt"}
        resolved = resolve_finetune_config(config)
        self.assertFalse(resolved["train_plus_during_adaptation"])
        self.assertIn("Frozen codeRecon", [s.name for s in describe_pipeline(resolved, "finetune_v3").stages])
        for key, value in (("train_plus_during_adaptation", True), ("plus_l1_loss_weight", 1),
                           ("pred_commit_loss_weight", .1), ("source_replay_enabled", True),
                           ("plus_loss_weight", float("nan")), ("target_grad_weight", -1),
                           ("target_grad_start_step", 1000), ("pred_freeze_codebook", False),
                           ("finetune_input_mode", "page"), ("source_plus_checkpoint", None)):
            with self.subTest(key=key), self.assertRaises(ValueError):
                resolve_finetune_config({**config, key: value})

    def test_formal_configs_only_add_frozen_arithmetic(self):
        for subset in (0, 1):
            suffix = "" if subset == 0 else "_subset1"
            base = load_yaml(f"configs/hex_rank2_v3only_ood_randomtriplet_structure0_1ppstyle{suffix}_10k.yaml")
            new = load_yaml(f"configs/hex_rank2_finetune_codeRecon_1ppstyle_sub{subset}_addw0049_10k.yaml")
            differences = {k for k in base.keys() | new.keys() if base.get(k) != new.get(k)}
            self.assertEqual(differences, {"run_name", "adaptation_mode", "source_plus_checkpoint",
                                          "plus_loss_weight", "target_grad_weight"})
            self.assertEqual(new["finetune_subset_seed"], subset)
            self.assertEqual(new["plus_loss_weight"], .0049)
            resolve_finetune_config(new)

    def test_teacher_load_preserves_rng_and_checks_source(self):
        v3 = SimpleNamespace(device=torch.device("cpu"))
        config = dict(source_plus_checkpoint="teacher.pt", resolved_v3_checkpoint_sha256="ok", content_symbols="01")

        def load(*args):
            torch.rand(100)
            return self.teacher, {"v3_checkpoint": "source.pt", "content_symbols": "01"}, {"step": 1}

        initial = torch.get_rng_state().clone()
        with patch("src.adapt.build_teacher_addition_model", side_effect=load), \
             patch("src.adapt.sha256_file", return_value="ok"):
            build_finetune_teacher(v3, config)
        self.assertTrue(torch.equal(initial, torch.get_rng_state()))
        with patch("src.adapt.build_teacher_addition_model", side_effect=load), \
             patch("src.adapt.sha256_file", return_value="different"), self.assertRaises(ValueError):
            build_finetune_teacher(v3, config)


if __name__ == "__main__":
    unittest.main()
