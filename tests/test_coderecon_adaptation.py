import unittest
from copy import deepcopy
from types import SimpleNamespace

import torch
import torch.nn.functional as F

from src.adapt import build_adaptation_optimizer_groups, configure_v3_adaptation
from src.objectives import adaptation_prediction_losses
from src.pipelines.adaptation import AdaptationBatchConfig
from src.pipelines.common import forward_v3_page
from src.plus_model import AdditionModel, ContentPlusNet, IdentityProjector


class CodeReconAdaptationTest(unittest.TestCase):
    def test_decoder_groups_partition_parameters_and_resume(self):
        model = torch.nn.Module()
        model.encoder = torch.nn.Linear(4, 4)
        model.decoder = torch.nn.Linear(4, 4)
        model.vq = torch.nn.Linear(4, 4)
        v3 = SimpleNamespace(model=model)
        plus = AdditionModel(IdentityProjector(4), ContentPlusNet(4, 8, 1))
        params, plus_params = configure_v3_adaptation(
            v3, plus, scope="full_v3", train_plus=False, freeze_vq_parameters=True
        )
        config = {"v3_adaptation_learning_rate": 3e-6, "decoder_adaptation_learning_rate": 1e-5}
        groups = build_adaptation_optimizer_groups(v3, params, plus_params, config)
        self.assertEqual([g["name"] for g in groups], ["v3", "decoder"])
        self.assertEqual([g["lr"] for g in groups], [3e-6, 1e-5])
        ids = [id(p) for g in groups for p in g["params"]]
        self.assertEqual(len(ids), len(set(ids)))
        self.assertEqual(set(ids), {id(p) for p in params})
        self.assertEqual({id(p) for p in groups[1]["params"]}, {id(p) for p in model.decoder.parameters()})
        optimizer = torch.optim.AdamW(groups)
        sum(p.square().sum() for p in params).backward()
        optimizer.step()
        restored = torch.optim.AdamW(build_adaptation_optimizer_groups(v3, params, [], config))
        restored.load_state_dict(optimizer.state_dict())
        self.assertEqual([g["lr"] for g in restored.param_groups], [3e-6, 1e-5])
        self.assertEqual(len(restored.state), len(params))
        for bad in (0, -1, float("nan"), float("inf")):
            with self.assertRaises(ValueError):
                build_adaptation_optimizer_groups(v3, params, [], {**config, "decoder_adaptation_learning_rate": bad})
        with self.assertRaisesRegex(ValueError, "trainable decoder"):
            build_adaptation_optimizer_groups(v3, list(model.encoder.parameters()), [], config)

    def test_equal_lr_split_matches_legacy_updates(self):
        model = torch.nn.Module()
        model.encoder = torch.nn.Linear(4, 4)
        model.decoder = torch.nn.Linear(4, 4)
        other = deepcopy(model)
        config = {"v3_adaptation_learning_rate": 3e-6}
        legacy_groups = build_adaptation_optimizer_groups(SimpleNamespace(model=model), list(model.parameters()), [], config)
        self.assertEqual([g["name"] for g in legacy_groups], ["v3"])
        split_groups = build_adaptation_optimizer_groups(SimpleNamespace(model=other), list(other.parameters()), [],
                                                         {**config, "decoder_adaptation_learning_rate": 3e-6})
        optimizers = [torch.optim.AdamW(g) for g in (legacy_groups, split_groups)]
        for _ in range(3):
            for module, optimizer in zip((model, other), optimizers):
                optimizer.zero_grad()
                sum(p.square().sum() for p in module.parameters()).backward()
                optimizer.step()
            for a, b in zip(model.parameters(), other.parameters()):
                self.assertTrue(torch.equal(a, b))

    def test_two_directions_equal_undetached_mse_gradients(self):
        torch.manual_seed(4)
        plus = ContentPlusNet(4, 16, 2)
        plus.requires_grad_(False)
        a, b, c = [torch.randn(3, 4, requires_grad=True) for _ in range(3)]
        raw = plus(a, b)
        atom = torch.randn_like(raw)
        pred = raw + (atom - raw).detach()
        losses = adaptation_prediction_losses(
            raw, pred, c, torch.zeros(3, dtype=torch.long),
            loss_mode="embedding_distance", mse_weight=.01, l1_weight=0.,
            target_grad_weight=1., target_vq_ce_weight=0.,
        )
        split = losses["pred_loss"] + losses["target_loss"]
        actual = torch.autograd.grad(split, (a, b, c), retain_graph=True)
        expected = torch.autograd.grad(.01 * F.mse_loss(pred, c), (a, b, c), retain_graph=True)
        for got, want in zip(actual, expected):
            self.assertGreater(float(got.norm()), 0.)
            torch.testing.assert_close(got, want)
        target_only = torch.autograd.grad(losses["target_loss"], (a, b, c), allow_unused=True, retain_graph=True)
        self.assertIsNone(target_only[0])
        self.assertIsNone(target_only[1])
        pred_only = torch.autograd.grad(losses["pred_loss"], c, allow_unused=True, retain_graph=True)[0]
        self.assertIsNone(pred_only)
        commitment = .001 * F.mse_loss(raw, pred.detach())
        commit_grads = torch.autograd.grad(commitment, (a, b, c), allow_unused=True, retain_graph=True)
        self.assertGreater(float(commit_grads[0].norm()), 0.)
        self.assertIsNone(commit_grads[2])
        (split + commitment).backward()
        self.assertTrue(all(p.grad is None for p in plus.parameters()))

    def test_full_v3_can_freeze_vq_parameters_explicitly(self):
        model = torch.nn.Module()
        model.encoder = torch.nn.Linear(4, 4)
        model.decoder = torch.nn.Linear(4, 4)
        model.vq = torch.nn.Linear(4, 4)
        v3 = SimpleNamespace(model=model)
        plus = AdditionModel(IdentityProjector(4), ContentPlusNet(4, 8, 1))
        params, plus_params = configure_v3_adaptation(
            v3, plus, scope="full_v3", train_plus=False, freeze_vq_parameters=True
        )
        self.assertEqual(len(params), 4)
        self.assertFalse(plus_params)
        self.assertFalse(any(p.requires_grad for p in model.vq.parameters()))
        self.assertTrue(all(p.requires_grad for p in model.encoder.parameters()))
        self.assertTrue(all(p.requires_grad for p in model.decoder.parameters()))

    def test_rank_replay_uses_native_values_from_same_forward(self):
        raw = torch.randn(2, 3, 4, requires_grad=True)
        native = raw * 2
        calls = []

        def forward(images, *, freeze_codebook, return_native):
            calls.append((freeze_codebook, return_native))
            return images, raw, raw, torch.zeros(2, 3).long(), raw.new_zeros(()), raw, native

        def loss(*args, native_vq):
            self.assertIs(native_vq, native)
            return {"total_loss": native_vq.square().mean()}

        output = forward_v3_page(
            SimpleNamespace(model=forward), torch.zeros(2, 3, 4),
            SimpleNamespace(rank_enabled=True, compute_loss=loss), freeze_codebook=True,
        )
        output.losses["total_loss"].backward()
        self.assertEqual(calls, [(True, True)])
        self.assertGreater(float(raw.grad.norm()), 0.)

    def test_commitment_default_preserves_historical_configs(self):
        from src.v3_wrapper import load_yaml
        config = load_yaml("configs/hex_agusa_repo_pred_targetvqce_v3w30_ce001_tripletrecon_r1_10k.yaml")
        self.assertEqual(AdaptationBatchConfig.from_config(config, 1).pred_commit_weight, 0.)
        new = load_yaml("configs/hex_rank2_codeRecon_adapt_recon1_10k.yaml")
        resolved = AdaptationBatchConfig.from_config(new, 1)
        self.assertEqual(resolved.pred_commit_weight, .001)
        self.assertEqual(resolved.target_grad_weight, 1.)


if __name__ == "__main__":
    unittest.main()
