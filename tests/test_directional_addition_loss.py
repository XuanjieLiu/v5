import unittest

import torch

from src.plus_model import (
    directional_addition_losses,
    scheduled_target_grad_weight,
)


class DirectionalAdditionLossTest(unittest.TestCase):
    def test_prediction_branch_does_not_update_target(self):
        pred = torch.tensor([[1.0, -1.0]], requires_grad=True)
        target = torch.tensor([[0.0, 2.0]], requires_grad=True)
        losses = directional_addition_losses(
            pred,
            target,
            mse_weight=1.0,
            l1_weight=1.0,
            target_grad_weight=0.0,
        )

        losses["pred_loss"].backward()

        self.assertGreater(float(pred.grad.abs().sum()), 0.0)
        self.assertIsNone(target.grad)

    def test_target_branch_does_not_update_prediction(self):
        pred = torch.tensor([[1.0, -1.0]], requires_grad=True)
        target = torch.tensor([[0.0, 2.0]], requires_grad=True)
        losses = directional_addition_losses(
            pred,
            target,
            mse_weight=1.0,
            l1_weight=1.0,
            target_grad_weight=0.25,
        )

        losses["target_loss"].backward()

        self.assertIsNone(pred.grad)
        self.assertGreater(float(target.grad.abs().sum()), 0.0)

    def test_zero_target_weight_matches_prediction_only_objective(self):
        pred = torch.randn(4, 8, requires_grad=True)
        target = torch.randn(4, 8, requires_grad=True)
        losses = directional_addition_losses(
            pred,
            target,
            mse_weight=1.0,
            l1_weight=0.5,
            target_grad_weight=0.0,
        )

        total = losses["pred_loss"] + losses["target_loss"]
        expected = torch.nn.functional.mse_loss(pred, target.detach()) + 0.5 * torch.nn.functional.l1_loss(
            pred, target.detach()
        )
        self.assertTrue(torch.equal(total, expected))

    def test_target_weight_schedule(self):
        self.assertEqual(scheduled_target_grad_weight(0.25, 1000, 1000, 4000), 0.0)
        self.assertAlmostEqual(
            scheduled_target_grad_weight(0.25, 3000, 1000, 4000), 0.125
        )
        self.assertEqual(scheduled_target_grad_weight(0.25, 5000, 1000, 4000), 0.25)
        self.assertEqual(scheduled_target_grad_weight(0.25, 9000, 1000, 4000), 0.25)

    def test_target_direction_can_use_weights_independent_of_prediction(self):
        pred = torch.tensor([[1.0, -1.0]], requires_grad=True)
        target = torch.tensor([[0.0, 2.0]], requires_grad=True)
        losses = directional_addition_losses(
            pred,
            target,
            mse_weight=0.0,
            l1_weight=0.0,
            target_grad_weight=0.1,
            target_mse_weight=1.0,
            target_l1_weight=1.0,
        )

        self.assertEqual(float(losses["pred_loss"]), 0.0)
        losses["target_loss"].backward()
        self.assertIsNone(pred.grad)
        self.assertGreater(float(target.grad.abs().sum()), 0.0)


if __name__ == "__main__":
    unittest.main()
