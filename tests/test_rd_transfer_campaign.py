import copy
import importlib.util
import json
from pathlib import Path
import tempfile
import unittest
from unittest.mock import patch

from src.pipelines.v3_finetuning import original_finetune_v3_config

ROOT = Path(__file__).resolve().parents[1]
spec = importlib.util.spec_from_file_location("rd_campaign", ROOT / "scripts/run_rd_source_campaign.py")
campaign = importlib.util.module_from_spec(spec)
spec.loader.exec_module(campaign)


class RDTransferTests(unittest.TestCase):
    def setUp(self):
        self.manifest = json.loads((ROOT / "configs/ibi/rd_source_age_campaign.json").read_text())

    def test_twelve_configs_match_original_protocols(self):
        self.assertEqual(len(campaign.validate_campaign(self.manifest)), 13)

    def test_rd_objective_removed_without_mutating_source(self):
        source = {"representation_distillation": {"enabled": True}, "model_config": {},
                  "loss_config": {"weights": {"recon_loss": 2}}}
        before = copy.deepcopy(source)
        config = original_finetune_v3_config(source, "fragment", 0)
        self.assertEqual(source, before)
        self.assertNotIn("representation_distillation", config)
        self.assertEqual(config["loss_config"]["weights"], dict(recon_loss=1., commit_loss=.1,
            content_loss=0., style_loss=0., sample_loss=0., fragment_loss=0.))

    def test_only_completed_atomic_snapshots_dispatch_once(self):
        with tempfile.TemporaryDirectory() as directory:
            self.manifest["source_checkpoint_dir"] = directory
            self.assertEqual(campaign.ready_arms(self.manifest, {}), [])
            path = Path(directory) / "cp_snapshot_epoch0.pt"
            Path(str(path) + ".tmp").touch()
            self.assertEqual(campaign.ready_arms(self.manifest, {}), [])
            path.touch()
            arms = campaign.ready_arms(self.manifest, {})
            self.assertEqual(len(arms), 3)
            self.assertTrue(all(a["epoch"] == 0 for a in arms))
            self.assertEqual(campaign.ready_arms(self.manifest, {a["run_name"]: "123" for a in arms}), [])

    def test_malformed_campaign_rejected(self):
        self.manifest["arms"].pop()
        with self.assertRaises(ValueError):
            campaign.validate_campaign(self.manifest)

    def test_submission_uses_gpu_and_absolute_wrapper(self):
        with tempfile.TemporaryDirectory() as directory, patch.object(campaign, "ROOT", Path(directory)), \
             patch.object(campaign.subprocess, "check_output", return_value="12345;cluster\n") as submit:
            self.assertEqual(campaign.submit_arm(self.manifest["arms"][0]), "12345")
            command = submit.call_args.args[0]
            self.assertIn("--gres=gpu:1", command)
            self.assertIn("--partition=ws-ia", command)
            self.assertIn(directory + "/scripts/run_rd_finetune_slurm.sh", command[-1])
