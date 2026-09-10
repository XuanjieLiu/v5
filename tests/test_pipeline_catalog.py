import json
import tempfile
import unittest
from pathlib import Path

from src.pipelines.catalog import (
    describe_adaptation_pipeline,
    describe_training_pipeline,
    write_pipeline_snapshot,
)


def active_losses(description):
    return {loss.name for loss in description.losses if loss.active}


class PipelineCatalogTest(unittest.TestCase):
    def test_dual_stream_training_reports_independent_style_relations(self):
        description = describe_training_pipeline(
            {
                "train_input_mode": "v3_page_plus_triplet",
                "train_v3": True,
                "v3_loss_weight": 1.0,
                "prediction_mode": "code_logits",
                "target_vq_ce_loss_weight": 1.0,
                "target_grad_weight": 0.1,
                "plus_loss_weight": 0.0,
                "plus_l1_loss_weight": 0.0,
            }
        )

        self.assertEqual(len(description.streams), 2)
        self.assertIn("share one style", description.streams[0].style_relation)
        self.assertIn("different seen styles", description.streams[1].style_relation)
        self.assertEqual(active_losses(description), {"V3 full", "target-VQ CE"})

    def test_explicit_target_distance_weights_activate_c_direction(self):
        description = describe_training_pipeline(
            {
                "train_input_mode": "image",
                "train_v3": True,
                "target_grad_weight": 0.25,
                "plus_loss_weight": 0.0,
                "plus_l1_loss_weight": 0.0,
                "target_grad_mse_loss_weight": 1.0,
            }
        )

        self.assertIn("target direction", active_losses(description))

    def test_adaptation_catalog_separates_replay_arithmetic_and_reconstruction(self):
        description = describe_adaptation_pipeline(
            {
                "adaptation_mode": "pred_only",
                "adaptation_prediction_loss": "target_vq_ce",
                "v3_adaptation_scope": "full_v3",
                "source_replay_enabled": True,
                "source_v3_loss_weight": 30.0,
                "target_vq_ce_loss_weight": 0.01,
                "triplet_self_recon_loss_weight": 1.0,
            }
        )

        self.assertEqual(
            active_losses(description),
            {"source replay V3", "target-VQ CE", "triplet self-reconstruction"},
        )
        self.assertEqual(len(description.streams), 2)

    def test_run_snapshot_contains_machine_and_human_readable_flow(self):
        config = {
            "adaptation_mode": "recon_only",
            "adaptation_prediction_loss": "embedding_distance",
        }
        with tempfile.TemporaryDirectory() as temp_dir:
            write_pipeline_snapshot(config, temp_dir, "adapt")
            payload = json.loads(
                (Path(temp_dir) / "pipeline.json").read_text(encoding="utf-8")
            )
            markdown = (Path(temp_dir) / "pipeline.md").read_text(
                encoding="utf-8"
            )

        self.assertEqual(payload["mode"], "recon_only")
        active = {loss["name"] for loss in payload["losses"] if loss["active"]}
        self.assertEqual(active, {"full-page OOD self-reconstruction"})
        self.assertIn("## Data streams", markdown)
        self.assertIn("## Losses", markdown)
        self.assertIn("MSE(decode(e,z_s), x)", markdown)


if __name__ == "__main__":
    unittest.main()
