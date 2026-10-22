import unittest
import random
from pathlib import Path
from tempfile import TemporaryDirectory
from types import SimpleNamespace
from unittest.mock import patch

import torch

from src.finetune_v3 import resolve_finetune_config
from src.finetune_visuals import recognition_limits
from src.pipelines.v3_finetuning import (
    configure_finetune_parameters, forward_finetune_page, original_finetune_v3_config,
    select_finetune_batch, iter_finetune_eval_batches, make_random_style_finetune_loader,
)
from src.v3_wrapper import load_yaml, prepend_sys_path
from src.pipelines.catalog import describe_pipeline


class V3FineTuneTest(unittest.TestCase):
    def test_random_style_config_and_safety_guards(self):
        a = load_yaml("configs/hex_rank2_v3only_ood_triplet_structure0_10k.yaml")
        b = load_yaml("configs/hex_rank2_v3only_ood_randomtriplet_structure0_10k.yaml")
        self.assertEqual({k for k in a.keys() | b.keys() if a.get(k) != b.get(k)},
                         {"run_name", "finetune_input_mode"})
        self.assertEqual(resolve_finetune_config(b)["v3_n_fragments"], 16)
        for change in ({"finetune_structure_loss_weight": 1}, {"decoder_style_mode": "page_mean"}):
            with self.assertRaises(ValueError):
                resolve_finetune_config({**b, **change})
        self.assertIn("independent", describe_pipeline(b, "finetune_v3").streams[0].style_relation)

    def test_random_triplets_are_independent_repeatable_and_preserve_crop_metadata(self):
        from PIL import Image
        from src.data import RandomStyleV3TripletDataset
        with TemporaryDirectory() as directory:
            for symbols in ("012", "120", "201"):
                for style, channel in (("pink", 0), ("cyan", 1), ("gold", 2)):
                    page = Image.new("RGB", (12, 4))
                    for pos, symbol in enumerate(symbols):
                        rgb = [0, 0, 0]
                        rgb[channel] = 60 + 60 * int(symbol)
                        page.paste(tuple(rgb), (4 * pos, 0, 4 * pos + 4, 4))
                    page.save(Path(directory) / f"{symbols}_{style}.png")
            data = RandomStyleV3TripletDataset(directory, content_symbols="012", fragment_len=4,
                                               deterministic=True, sample_seed=7701)
            rng_state = random.getstate()
            rows = [data[idx % len(data)] for idx in range(100)]
            self.assertEqual(random.getstate(), rng_state)
            self.assertTrue(any(len(set(row["style_labels"].tolist())) > 1 for row in rows))
            for idx, row in enumerate(rows):
                torch.testing.assert_close(row["images"], data[idx % len(data)]["images"])
                self.assertEqual(row["images"].shape, (3, 3, 4, 4))
                a, b, c = row["sampled_numbers"].tolist()
                self.assertEqual(a + b, c)
                for i, path in enumerate(row["page_paths"]):
                    symbols, style = Path(path).stem.rsplit("_", 1)
                    number = row["sampled_numbers"][i].item()
                    self.assertEqual(symbols[row["fragment_positions"][i]], str(number))
                    expected, _, _ = data.page_index.fragment_from_record(
                        str(number), next(record for record in data.records if str(record.path) == path))
                    torch.testing.assert_close(row["images"][i], expected)
                    self.assertEqual(row["style_labels"][i], data.page_index.style_to_idx[style])
            config = {"content_symbols": "012", "fragment_len": 4, "num_workers": 0,
                      "finetune_triplet_eval_seed": 7701, "seed": 0, "val_max_pages": 5,
                      "batch_size": 4, "eval_page_batch_size": 2, "pin_memory": False,
                      "finetune_drop_last": True, "finetune_input_mode": "random_style_triplet"}
            train = make_random_style_finetune_loader(config, directory, training=True)
            self.assertEqual([len(batch["images"]) for batch in train], [4, 4])
            val = make_random_style_finetune_loader(config, directory, training=False)
            first = list(iter_finetune_eval_batches(val, config))
            second = list(iter_finetune_eval_batches(val, config))
            self.assertEqual(sum(len(batch["images"]) for batch in first), 5)
            for left, right in zip(first, second):
                torch.testing.assert_close(left["images"], right["images"])
                self.assertEqual(left["page_paths"], right["page_paths"])

    def test_triplet_configs_only_change_structure_and_name(self):
        a = load_yaml("configs/hex_rank2_v3only_ood_triplet_structure1_10k.yaml")
        b = load_yaml("configs/hex_rank2_v3only_ood_triplet_structure0_10k.yaml")
        self.assertEqual({k for k in a.keys() | b.keys() if a.get(k) != b.get(k)},
                         {"run_name", "finetune_structure_loss_weight"})
        self.assertEqual(a["batch_size"] * 3, 510)
        self.assertTrue(a["finetune_drop_last"])
        self.assertEqual(describe_pipeline(b, "finetune_v3").losses[1].active, False)

    def test_same_page_triplet_selection_and_repeatable_validation(self):
        config = load_yaml("configs/hex_rank2_v3only_ood_triplet_structure1_10k.yaml")
        labels = torch.stack([torch.randperm(16) for _ in range(170)])
        batch = {"images": labels[:, :, None, None, None].float(),
                 "content_labels": labels,
                 "style_labels": torch.arange(170)[:, None].expand(-1, 16)}
        rng_state = torch.random.get_rng_state()
        a = next(iter_finetune_eval_batches([batch], config))
        b = next(iter_finetune_eval_batches([batch], config))
        self.assertEqual(a["images"].shape, (170, 3, 1, 1, 1))
        torch.testing.assert_close(a["images"].flatten(2)[:, :, 0], a["sampled_numbers"].float())
        self.assertTrue(torch.equal(a["images"], b["images"]))
        self.assertTrue(torch.equal(torch.random.get_rng_state(), rng_state))
        self.assertTrue((a["sampled_numbers"][:, :2].sum(1) == a["sampled_numbers"][:, 2]).all())
        self.assertTrue((a["style_labels"] == torch.arange(170)[:, None]).all())
        self.assertIs(select_finetune_batch(batch, {"finetune_input_mode": "page"}, None), batch)
        bad = dict(batch, content_labels=torch.full_like(labels, -1))
        with self.assertRaises(ValueError):
            next(iter_finetune_eval_batches([bad], config))

    def test_full_training_batches_have_no_tail(self):
        from src.data import make_v3_page_loader
        with patch("src.data.V3PageDataset", return_value=list(range(341))):
            loader = make_v3_page_loader("unused", batch_size=170, drop_last=True)
            self.assertEqual([len(batch) for batch in loader], [170, 170])

    def test_structure_off_keeps_only_reconstruction_and_commitment_gradients(self):
        root = Path(__file__).resolve().parents[2] / "variance-versus-invariance"
        with prepend_sys_path(root):
            from model.v3_loss import V3Loss
        torch.manual_seed(1021)
        raw = torch.randn(4, 3, 8, requires_grad=True)
        style = torch.randn(4, 3, 8, requires_grad=True)
        reconstruction = torch.randn(4, 3, 2, requires_grad=True)
        target = torch.randn_like(reconstruction)
        commit = torch.tensor(.3, requires_grad=True)
        outputs = []
        for weight in (0, 1):
            config = original_finetune_v3_config({"model_config": {}}, "fragment", weight)
            outputs.append(V3Loss(config["loss_config"]).compute_loss(
                reconstruction, raw, raw.detach(), commit, style, target))
        off, on = outputs
        expected = torch.nn.functional.mse_loss(reconstruction, target) + .1 * commit
        torch.testing.assert_close(off["total_loss"], expected)
        torch.testing.assert_close(on["total_loss"] - off["total_loss"], off["v3_loss"])
        self.assertGreater(off["v3_loss"].item(), 0)
        grads = torch.autograd.grad(off["total_loss"], (raw, style, commit))
        self.assertEqual(grads[0].abs().sum().item(), 0)
        self.assertEqual(grads[1].abs().sum().item(), 0)
        torch.testing.assert_close(grads[2], torch.tensor(.1))

    def test_invalid_input_mode_and_structure_weight_fail_closed(self):
        base = load_yaml("configs/hex_rank2_v3only_ood_fragment_10k.yaml")
        for key, value in (("finetune_input_mode", "unknown_mode"),
                           ("finetune_structure_loss_weight", -1),
                           ("finetune_structure_loss_weight", float("nan"))):
            with self.assertRaises(ValueError):
                resolve_finetune_config({**base, key: value})

    def test_matched_configs_only_change_style_mode_and_name(self):
        a = load_yaml("configs/hex_rank2_v3only_ood_mean_10k.yaml")
        b = load_yaml("configs/hex_rank2_v3only_ood_fragment_10k.yaml")
        self.assertEqual({k for k in a.keys() | b.keys() if a.get(k) != b.get(k)},
                         {"run_name", "decoder_style_mode"})
        self.assertEqual(resolve_finetune_config(a)["v3_n_fragments"], 16)
        pipeline = describe_pipeline(a, "finetune_v3")
        self.assertEqual(len(pipeline.losses), 3)
        self.assertIn("16", pipeline.streams[0].batch)
        self.assertNotIn("plus", " ".join(stage.name for stage in pipeline.stages))

    def test_original_objective_does_not_mutate_source_config(self):
        source = {"model_config": {"decoder_style_mode": "page_mean"},
                  "loss_config": {"rank_regularization": {"enabled": True}}}
        effective = original_finetune_v3_config(source, "fragment")
        self.assertEqual(source["model_config"]["decoder_style_mode"], "page_mean")
        self.assertNotIn("rank_regularization", effective["loss_config"])
        weights = effective["loss_config"]["weights"]
        self.assertEqual(weights["commit_loss"], .1)
        self.assertEqual(sum(weights.values()), 5.1)
        with self.assertRaises(ValueError):
            original_finetune_v3_config(source, "bad")

    def test_rejects_teacher_replay_and_codebook_updates(self):
        base = load_yaml("configs/hex_rank2_v3only_ood_mean_10k.yaml")
        for key, value in (("source_replay_enabled", True), ("source_plus_checkpoint", "x.pt"),
                           ("ood_update_codebook", True), ("plus_loss_weight", .01),
                           ("target_grad_weight", 1), ("resume_checkpoint", "x.pt")):
            with self.subTest(key=key), self.assertRaises(ValueError):
                resolve_finetune_config({**base, key: value})

    def test_encoder_decoder_train_vq_frozen_and_bn_updates(self):
        model = torch.nn.Module()
        model.encoder = torch.nn.Sequential(torch.nn.Linear(4, 4), torch.nn.BatchNorm1d(4))
        model.decoder = torch.nn.Linear(4, 4)
        model.vq = torch.nn.Linear(4, 4)
        v3 = SimpleNamespace(model=model, device=torch.device("cpu"),
                             set_trainable=lambda flag: model.requires_grad_(flag))
        params = configure_finetune_parameters(v3)
        self.assertEqual({id(p) for p in params},
                         {id(p) for m in (model.encoder, model.decoder) for p in m.parameters()})
        images = torch.randn(8, 4)
        model.eval()

        def fake_forward(wrapper, data, loss, *, freeze_codebook):
            self.assertTrue(freeze_codebook)
            self.assertTrue(wrapper.model.training)
            return wrapper.model.decoder(wrapper.model.encoder(data)).square().mean()

        before = model.encoder[1].num_batches_tracked.clone()
        # Labels are deliberately unusable; only images may enter this path.
        with patch("src.pipelines.v3_finetuning.forward_v3_page", side_effect=fake_forward):
            loss = forward_finetune_page(v3, None, {"images": images, "content_labels": object()})
        loss.backward()
        self.assertGreater(model.encoder[1].num_batches_tracked.item(), before.item())
        self.assertTrue(all(p.grad is None for p in model.vq.parameters()))
        self.assertTrue(any(p.grad is not None for p in model.encoder.parameters()))
        self.assertTrue(any(p.grad is not None for p in model.decoder.parameters()))

    def test_recognition_range_is_baseline_minus_point_three(self):
        self.assertEqual(recognition_limits(.2), (0., 1.))
        self.assertAlmostEqual(recognition_limits(.85)[0], .55)
        self.assertEqual(recognition_limits(1.), (.7, 1.))

    def test_source_and_ood_visual_titles_are_distinct(self):
        from matplotlib.axes import Axes
        from matplotlib.figure import Figure
        from src.adaptation_visuals import _plot_code_match, _plot_reconstruction
        images = torch.zeros(1, 2, 3, 4, 4)
        with TemporaryDirectory() as directory:
            for domain in ("ood", "source"):
                with patch.object(Axes, "set_title", autospec=True) as title:
                    _plot_code_match(
                        confusion=[[1, 0], [0, 1]], symbols="01",
                        output_path=Path(directory) / "match.png",
                        state_label="baseline", mapping_label="current", domain=domain,
                    )
                    self.assertTrue(title.call_args.args[1].startswith(domain.upper()))
                with patch.object(Figure, "suptitle", autospec=True) as title:
                    _plot_reconstruction(
                        encoded={"images": images, "reconstructions": images,
                                 "indices": torch.tensor([[0, 1]])},
                        labels=torch.tensor([[0, 1]]), styles=["example"], symbols="01",
                        code_to_label={0: 0, 1: 1},
                        output_path=Path(directory) / "recon.png",
                        state_label="baseline", domain=domain,
                    )
                    self.assertTrue(title.call_args.args[1].startswith(domain.upper()))

    def test_style_pooling_changes_only_decoder_input_and_preserves_gradient(self):
        root = Path(__file__).resolve().parents[2] / "variance-versus-invariance"
        with prepend_sys_path(root):
            from model.autoencoder import CSAE
        style = torch.randn(2, 16, 4, requires_grad=True)
        mean = CSAE.decoder_style_input(SimpleNamespace(active_decoder_style_mode="page_mean"), style)
        fragment = CSAE.decoder_style_input(SimpleNamespace(active_decoder_style_mode="fragment"), style)
        self.assertIs(fragment, style)
        torch.testing.assert_close(mean, style.mean(1, keepdim=True).expand_as(style))
        mean.sum().backward()
        torch.testing.assert_close(style.grad, torch.ones_like(style))


if __name__ == "__main__":
    unittest.main()
