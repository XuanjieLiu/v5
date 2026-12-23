import unittest
import random
from pathlib import Path
from tempfile import TemporaryDirectory
from types import SimpleNamespace
from unittest.mock import patch

import torch

from src.finetune_v3 import resolve_finetune_config
from src.finetune_visuals import recognition_limits
from src.pipelines.iid_finetuning import IIDReconstructionLoss, fixed_cell_metrics, make_iid_loader
from src.pipelines.v3_finetuning import (
    configure_finetune_parameters, forward_finetune_page, original_finetune_v3_config,
    select_finetune_batch, iter_finetune_eval_batches, make_random_style_finetune_loader,
)
from src.v3_wrapper import load_yaml, prepend_sys_path
from src.pipelines.catalog import describe_pipeline


class V3FineTuneTest(unittest.TestCase):
    def test_iid_recipe_guards_and_singleton_loss(self):
        base = load_yaml("configs/hex_rank2_v3only_ood_randomtriplet_structure0_10k.yaml")
        iid = {**base, "finetune_input_mode": "iid_image", "finetune_cell_split": "full", "batch_size": 510}
        self.assertEqual(resolve_finetune_config(iid)["v3_n_fragments"], 16)
        matched = {**iid, "finetune_train_images_per_cell": 128}
        self.assertEqual(resolve_finetune_config(matched)["finetune_train_images_per_cell"], 128)
        for change in ({"finetune_train_images_per_cell": -1}, {"finetune_train_images_per_cell": True},
                       {"finetune_train_images_per_cell": 1.5}, {"finetune_cell_split": "complement"}):
            with self.subTest(change=change), self.assertRaises(ValueError):
                resolve_finetune_config({**matched, **change})
        with self.assertRaises(ValueError):
            resolve_finetune_config({**base, "finetune_train_images_per_cell": 128})
        for change in ({"finetune_cell_split": "bad"}, {"decoder_style_mode": "page_mean"},
                       {"finetune_input_mode": "random_style_triplet"}, {"ood_update_codebook": True},
                       {"finetune_structure_loss_weight": 1}, {"finetune_recon_loss_weight": 3}):
            with self.subTest(change=change), self.assertRaises(ValueError):
                resolve_finetune_config({**iid, **change})
        output = torch.ones(2, 1, 3, 4, 4, requires_grad=True)
        commitment = torch.tensor(.5, requires_grad=True)
        losses = IIDReconstructionLoss().compute_loss(output, None, None, commitment, None, torch.zeros_like(output))
        self.assertAlmostEqual(losses["total_loss"].item(), 1.05)
        losses["total_loss"].backward()
        self.assertAlmostEqual(commitment.grad.item(), .1)
        self.assertTrue(torch.isfinite(output.grad).all())

    def test_iid_train_val_exclude_unseen_cells_and_test_covers_both(self):
        from PIL import Image
        config = dict(content_symbols="0123", fragment_len=4, seed=11, batch_size=5, num_workers=0,
                      max_steps=10, pin_memory=False, val_max_pages=2, ood_test_max_pages=0,
                      eval_page_batch_size=2, finetune_input_mode="iid_image")
        with TemporaryDirectory() as directory:
            for style_idx, style in enumerate(("cyan", "pink")):
                for seq in ("3201", "1302"):
                    page = Image.new("RGB", (16, 4))
                    for pos, label in enumerate(seq):
                        page.paste((int(label), style_idx, 0), (4 * pos, 0, 4 * pos + 4, 4))
                    page.save(Path(directory) / f"{seq}_{style}.png")
            for split in ("full", "checkerboard", "complement"):
                config["finetune_cell_split"] = split
                eligible = {(s, k) for s in range(2) for k in range(4)
                            if split == "full" or (s + k) % 2 == int(split == "complement")}
                train = make_iid_loader(config, directory, training=True)
                self.assertEqual(len(train.dataset), 2 * len(eligible))
                self.assertEqual(len(train), 10)
                self.assertTrue(train.sampler.replacement)
                self.assertEqual(list(train.sampler), list(make_iid_loader(config, directory, training=True).sampler))
                draws = torch.cat([batch["images"] for batch in train])
                self.assertEqual(draws.shape, (50, 1, 3, 4, 4))
                pixels = ((draws[:, 0, :2, 0, 0] + 1) * 127.5).round().int().tolist()
                self.assertTrue(all((s, k) in eligible for k, s in pixels))
                val = next(iter(make_iid_loader(config, directory)))
                self.assertEqual(val["style_name"], ["cyan", "pink"])
                self.assertEqual({(s, k) for s, row in enumerate(val["content_labels"].tolist()) for k in row},
                                 eligible)
                test = make_iid_loader(config, directory, test=True)
                self.assertEqual(sum(row["content_labels"].numel() for row in test), 16)

    def test_iid_matched_pool_balances_every_cell_and_preserves_page_draws(self):
        from PIL import Image
        config = dict(content_symbols="0123", fragment_len=4, seed=11, batch_size=5, num_workers=0,
                      max_steps=10, pin_memory=False, val_max_pages=2, ood_test_max_pages=0,
                      eval_page_batch_size=2, finetune_input_mode="iid_image", finetune_cell_split="full")
        matched = {**config, "finetune_train_images_per_cell": 2, "finetune_subset_seed": 17}
        with TemporaryDirectory() as directory:
            for style in ("cyan", "pink"):
                for seq in ("3201", "1302", "0123", "2013"):
                    page = Image.new("RGB", (16, 4))
                    for pos, label in enumerate(seq):
                        page.paste((int(label), 0, 0), (4 * pos, 0, 4 * pos + 4, 4))
                    page.save(Path(directory) / f"{seq}_{style}.png")

            def train(**overrides):
                return make_iid_loader({**matched, **overrides}, directory, training=True)

            loader = train()
            manifest = loader.dataset.sampling_manifest()
            self.assertEqual(manifest["selected_fragment_count"], 16)
            self.assertEqual(manifest["images_per_cell"], 2)
            self.assertEqual(manifest["subset_sha256"], train().dataset.sampling_manifest()["subset_sha256"])
            changed = train(finetune_subset_seed=18).dataset.sampling_manifest()
            self.assertNotEqual(manifest["subset_sha256"], changed["subset_sha256"])
            for style in ("cyan", "pink"):
                labels = [k for p in manifest["pages"] if p["style"] == style for k in p["content_indices"]]
                self.assertEqual(sorted(labels), sorted(list(range(4)) * 2))
            for index, page in enumerate(manifest["pages"]):
                self.assertEqual(len(set(page["content_indices"])), 2)
                for offset, label in enumerate(page["content_indices"]):
                    pixel = loader.dataset[index * 2 + offset]["images"][0, 0, 0, 0]
                    self.assertEqual(round(float((pixel + 1) * 127.5)), label)
            draws = list(loader.sampler)
            for split in ("checkerboard", "complement"):
                other = make_iid_loader({**config, "finetune_cell_split": split}, directory, training=True)
                self.assertEqual(draws, list(other.sampler))
                self.assertEqual(loader.dataset.pages, other.dataset.pages)
                self.assertEqual(loader.dataset.per_page, other.dataset.per_page)
            for test in (False, True):
                self.assertEqual(make_iid_loader(matched, directory, test=test).dataset.sampling_manifest(),
                                 make_iid_loader(config, directory, test=test).dataset.sampling_manifest())
            with self.assertRaisesRegex(ValueError, "Matched half-pool"):
                train(finetune_train_images_per_cell=3)

    def test_fixed_metrics_distinguish_exposure_from_parity(self):
        cells = {s: [{"count": 2, "correct": int(i == k) * 2} for k in range(2)]
                 for i, s in enumerate(("cyan", "pink"))}
        full = fixed_cell_metrics(cells, sorted(cells), "full")
        split = fixed_cell_metrics(cells, sorted(cells), "checkerboard")
        self.assertEqual(full["fixed_by_parity"], split["fixed_by_parity"])
        self.assertEqual(full["fixed_by_exposure"]["exposed"]["accuracy"], .5)
        self.assertIsNone(full["fixed_by_exposure"]["heldout"]["accuracy"])
        self.assertEqual(split["fixed_by_exposure"]["exposed"]["accuracy"], 1.)
        self.assertEqual(split["fixed_by_exposure"]["heldout"], {"count": 4, "correct": 0, "accuracy": 0.})

    def test_bn_and_reconstruction_controls_preserve_default_recipe(self):
        base = load_yaml("configs/hex_rank2_v3only_ood_randomtriplet_structure0_10k.yaml")
        resolved = resolve_finetune_config(base)
        self.assertTrue(resolved["finetune_update_bn_stats"])
        self.assertEqual(resolved["finetune_recon_loss_weight"], 1.)
        for key, invalid in (("finetune_update_bn_stats", "false"),
                             ("finetune_update_bn_stats", 0),
                             ("finetune_recon_loss_weight", -1),
                             ("finetune_recon_loss_weight", float("nan")),
                             ("finetune_recon_loss_weight", float("inf"))):
            with self.subTest(key=key, value=invalid), self.assertRaises(ValueError):
                resolve_finetune_config({**base, key: invalid})
        bn = load_yaml("configs/hex_rank2_v3only_ood_randomtriplet_structure0_bnfixed_10k.yaml")
        slow = load_yaml("configs/hex_rank2_v3only_ood_randomtriplet_structure0_oldhp_10k.yaml")
        self.assertEqual({k for k in base.keys() | bn.keys() if base.get(k) != bn.get(k)},
                         {"run_name", "finetune_update_bn_stats"})
        self.assertEqual({k for k in base.keys() | slow.keys() if base.get(k) != slow.get(k)},
                         {"run_name", "finetune_recon_loss_weight", "v3_adaptation_learning_rate",
                          "v3_adaptation_weight_decay"})
        pipeline = describe_pipeline(bn, "finetune_v3")
        self.assertEqual(sum("frozen source running statistics" in stage.parameter_state
                             for stage in pipeline.stages), 2)
        self.assertEqual(describe_pipeline(slow, "finetune_v3").losses[0].weight, "3.0")
        for subset in (0, 1):
            old = load_yaml(f"configs/hex_rank2_finetune_codeRecon_1ppstyle_sub{subset}_addw0049_10k.yaml")
            new = load_yaml(f"configs/hex_rank2_finetune_codeRecon_1ppstyle_sub{subset}_addw0005_10k.yaml")
            self.assertEqual({k for k in old.keys() | new.keys() if old.get(k) != new.get(k)},
                             {"run_name", "plus_loss_weight"})
            self.assertEqual(new["plus_loss_weight"], .0005)

    def test_frozen_bn_uses_running_statistics_but_affine_and_encoder_train(self):
        model = torch.nn.Module()
        model.encoder = torch.nn.Sequential(torch.nn.Linear(4, 4), torch.nn.BatchNorm1d(4))
        model.decoder = torch.nn.Sequential(torch.nn.Linear(4, 4), torch.nn.BatchNorm1d(4))
        model.vq = torch.nn.Linear(4, 4)
        v3 = SimpleNamespace(model=model, device=torch.device("cpu"),
                             set_trainable=lambda flag: model.requires_grad_(flag))
        params = configure_finetune_parameters(v3)
        optimizer = torch.optim.SGD(params, lr=.01)
        bn_modules = (model.encoder[1], model.decoder[1])
        before = {key: value.clone() for key, value in model.named_buffers()}
        initial_affine = [module.weight.detach().clone() for module in bn_modules]

        def forward(wrapper, images, loss_fn, *, freeze_codebook):
            self.assertTrue(wrapper.model.training)
            self.assertTrue(freeze_codebook)
            self.assertTrue(all(not module.training for module in bn_modules))
            return model.decoder(model.encoder(images)).square().mean()

        for _ in range(3):
            model.eval()  # Like the validation call between training batches.
            optimizer.zero_grad(set_to_none=True)
            with patch("src.pipelines.v3_finetuning.forward_v3_page", side_effect=forward):
                loss = forward_finetune_page(v3, None, {"images": torch.randn(8, 4) + 5},
                                             update_bn_stats=False)
            loss.backward()
            self.assertTrue(all(module.weight.grad.norm() > 0 for module in bn_modules))
            self.assertGreater(model.encoder[0].weight.grad.norm().item(), 0)
            optimizer.step()
        for key, value in model.named_buffers():
            torch.testing.assert_close(value, before[key], rtol=0, atol=0)
        self.assertTrue(all(not torch.equal(module.weight, old)
                            for module, old in zip(bn_modules, initial_affine)))

    def test_reconstruction_weight_scales_only_pixel_loss_and_gradient(self):
        root = Path(__file__).resolve().parents[2] / "variance-versus-invariance"
        with prepend_sys_path(root):
            from model.v3_loss import V3Loss
        raw = torch.randn(4, 3, 8, requires_grad=True)
        style = torch.randn(4, 3, 8, requires_grad=True)
        recon = torch.randn(4, 3, 2, requires_grad=True)
        commit = torch.tensor(.3, requires_grad=True)
        outputs = []
        for weight in (1, 3):
            cfg = original_finetune_v3_config({"model_config": {}}, "fragment", 0,
                                              recon_weight=weight)
            outputs.append(V3Loss(cfg["loss_config"]).compute_loss(
                recon, raw, raw.detach(), commit, style, torch.zeros_like(recon)))
        baseline, scaled = outputs
        torch.testing.assert_close(scaled["total_loss"] - baseline["total_loss"],
                                   2 * baseline["recon_loss"])
        first = torch.autograd.grad(baseline["total_loss"], (recon, commit), retain_graph=True)
        second = torch.autograd.grad(scaled["total_loss"], (recon, commit))
        torch.testing.assert_close(second[0], 3 * first[0])
        torch.testing.assert_close(second[1], first[1])

    def test_fewshot_config_only_changes_training_pool(self):
        base = load_yaml("configs/hex_rank2_v3only_ood_randomtriplet_structure0_10k.yaml")
        for pages_per_style in (16, 4, 1):
            with self.subTest(pages_per_style=pages_per_style):
                fewshot = load_yaml(
                    f"configs/hex_rank2_v3only_ood_randomtriplet_structure0_{pages_per_style}ppstyle_10k.yaml")
                self.assertEqual({k for k in base.keys() | fewshot.keys() if base.get(k) != fewshot.get(k)},
                                 {"run_name", "finetune_train_pages_per_style", "finetune_subset_seed"})
                self.assertEqual(resolve_finetune_config(fewshot)["finetune_train_pages_per_style"], pages_per_style)
                self.assertIn(f"{pages_per_style} pages per style",
                              " ".join(describe_pipeline(fewshot, "finetune_v3").notes))
        for key in ("finetune_train_pages_per_style", "finetune_subset_seed"):
            for invalid in (-1, 1.5, True):
                with self.assertRaises(ValueError):
                    resolve_finetune_config({**base, key: invalid})
        with self.assertRaises(ValueError):
            resolve_finetune_config({**fewshot, "finetune_input_mode": "page"})

    def test_recognition_eval_is_read_only_and_uses_supplied_mapping(self):
        from src.adapt import evaluate_content_recognition

        class Rows(list):
            style_to_idx = {"pink": 0}

        rows = Rows([{"images": torch.tensor([[2., -2.], [-2., 2.]]),
                      "content_labels": torch.tensor([0, 1]),
                      "style_labels": torch.zeros(2, dtype=torch.long),
                      "page_path": "01_pink.png", "style_name": "pink"}])
        loader = torch.utils.data.DataLoader(rows, batch_size=1)
        model = torch.nn.Module()
        model.encoder = torch.nn.BatchNorm1d(2)
        model.vq = torch.nn.Module()
        model.vq.register_buffer("codebook", torch.eye(2))
        model.train()
        model.encoder.weight.grad = torch.ones_like(model.encoder.weight)
        before = {key: value.clone() for key, value in model.state_dict().items()}

        def encode(images, *, freeze_codebook):
            self.assertFalse(torch.is_grad_enabled())
            self.assertFalse(model.training)
            self.assertFalse(model.encoder.training)
            self.assertTrue(freeze_codebook)
            content = model.encoder(images.reshape(-1, 2)).reshape_as(images)
            return content, content, content, content.argmax(-1), torch.tensor(0.)

        v3 = SimpleNamespace(model=model, device=torch.device("cpu"), encode_and_quantize=encode)
        with patch("src.adapt.make_limited_page_loader", return_value=loader):
            for mapping, expected in (({0: 0, 1: 1}, 1.), ({0: 1, 1: 0}, 0.)):
                result = evaluate_content_recognition(
                    v3, "unused", mapping, batch_size=1, fragment_len=1,
                    content_symbols="01", operation_label_count=2)
                self.assertEqual(result["all_accuracy"], expected)
                self.assertEqual(result["oracle_one_to_one_accuracy"], 1.)
                self.assertTrue(model.training)
        for key, value in model.state_dict().items():
            torch.testing.assert_close(value, before[key], rtol=0, atol=0)
        torch.testing.assert_close(model.encoder.weight.grad, torch.ones(2), rtol=0, atol=0)
        self.assertIsNone(model.encoder.bias.grad)

    def test_validation_loss_disables_gradients_and_bn_updates(self):
        from src.train import evaluate_v3_page_loss

        model = torch.nn.BatchNorm1d(2)
        model.train()
        before = {key: value.clone() for key, value in model.state_dict().items()}
        v3 = SimpleNamespace(model=model, device=torch.device("cpu"),
                             eval=model.eval, train=model.train)

        def forward(wrapper, images, loss_fn, *, freeze_codebook):
            self.assertFalse(torch.is_grad_enabled())
            self.assertFalse(wrapper.model.training)
            self.assertTrue(freeze_codebook)
            value = model(images).square().mean()
            self.assertFalse(value.requires_grad)
            return SimpleNamespace(losses={"total_loss": value, "recon_loss": value})

        with patch("src.train.forward_v3_page", side_effect=forward):
            result = evaluate_v3_page_loss(v3, None, [{"images": torch.ones(2, 2)}])
        self.assertEqual(result["count"], 2)
        self.assertTrue(model.training)
        self.assertTrue(all(param.grad is None for param in model.parameters()))
        for key, value in model.state_dict().items():
            torch.testing.assert_close(value, before[key], rtol=0, atol=0)

    def test_balanced_subset_keeps_full_batches_and_never_changes_validation(self):
        from PIL import Image
        from src.data import RandomStyleV3TripletDataset
        with TemporaryDirectory() as directory:
            for symbols in ("012", "120", "201", "021", "102", "210"):
                for style in ("pink", "cyan", "gold"):
                    Image.new("RGB", (12, 4)).save(Path(directory) / f"{symbols}_{style}.png")
            kwargs = dict(content_symbols="012", fragment_len=4, deterministic=True, subset_seed=0)
            rng_before = random.getstate()
            data = RandomStyleV3TripletDataset(directory, pages_per_style=1, **kwargs)
            same = RandomStyleV3TripletDataset(directory, pages_per_style=1, **kwargs)
            larger = RandomStyleV3TripletDataset(directory, pages_per_style=2, **kwargs)
            self.assertEqual(random.getstate(), rng_before)
            self.assertEqual(data.records, same.records)
            self.assertTrue({r.path for r in data.records} <= {r.path for r in larger.records})
            self.assertEqual(len(data.records), 3)
            self.assertEqual(len(data), 18)
            manifest = data.sampling_manifest()
            self.assertEqual(manifest["selected_fragment_count"], 9)
            self.assertEqual(set(manifest["style_page_counts"].values()), {1})
            self.assertEqual({count for values in manifest["color_character_counts"].values()
                              for count in values.values()}, {1})
            selected = {str(r.path) for r in data.records}
            for idx in range(len(data)):
                self.assertTrue(set(data[idx]["page_paths"]) <= selected)
            with self.assertRaises(ValueError):
                RandomStyleV3TripletDataset(directory, pages_per_style=7, **kwargs)
            config = {"content_symbols": "012", "fragment_len": 4, "num_workers": 0,
                      "finetune_triplet_eval_seed": 7701, "seed": 0, "val_max_pages": 5,
                      "batch_size": 8, "eval_page_batch_size": 2, "pin_memory": False,
                      "finetune_drop_last": True, "finetune_input_mode": "random_style_triplet",
                      "finetune_train_pages_per_style": 1, "finetune_subset_seed": 0}
            train = make_random_style_finetune_loader(config, directory, training=True)
            self.assertEqual([len(batch["images"]) for batch in train], [8, 8])
            val = make_random_style_finetune_loader(config, directory, training=False)
            baseline = make_random_style_finetune_loader(
                {**config, "finetune_train_pages_per_style": 0}, directory, training=False)
            self.assertEqual(len(val.dataset.records), 5)
            for left, right in zip(val, baseline):
                self.assertEqual(left["page_paths"], right["page_paths"])
                torch.testing.assert_close(left["images"], right["images"])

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

    def test_rejects_teacher_replay_and_source_codebook_updates(self):
        base = load_yaml("configs/hex_rank2_v3only_ood_mean_10k.yaml")
        for key, value in (("source_replay_enabled", True), ("source_plus_checkpoint", "x.pt"),
                           ("source_update_codebook", True), ("plus_loss_weight", .01),
                           ("target_grad_weight", 1), ("resume_checkpoint", "x.pt")):
            with self.subTest(key=key), self.assertRaises(ValueError):
                resolve_finetune_config({**base, key: value})

    def test_open_codebook_configs_change_only_image_ema(self):
        for name in ("hex_rank2_v3only_ood_randomtriplet_structure0_1ppstyle_subset1",
                     "hex_rank2_finetune_codeRecon_1ppstyle_sub1_addw0049"):
            base = load_yaml(f"configs/{name}_10k.yaml")
            opened = load_yaml(f"configs/{name}_opencb_10k.yaml")
            self.assertEqual({k for k in base.keys() | opened.keys() if base.get(k) != opened.get(k)},
                             {"run_name", "ood_update_codebook"})
            self.assertFalse(resolve_finetune_config(base)["ood_update_codebook"])
            config = resolve_finetune_config(opened)
            self.assertTrue(config["ood_update_codebook"])
            self.assertFalse(config["source_update_codebook"])
            pipeline = describe_pipeline(config, "finetune_v3")
            self.assertIn("image-path EMA updates", next(s.parameter_state for s in pipeline.stages if s.name == "V3 VQ"))
            for invalid in ("true", 1, None):
                with self.assertRaises(ValueError):
                    resolve_finetune_config({**base, "ood_update_codebook": invalid})

    def test_image_ema_switch_is_independent_of_bn_switch(self):
        model = torch.nn.Sequential(torch.nn.Linear(4, 4), torch.nn.BatchNorm1d(4))
        v3 = SimpleNamespace(model=model, device=torch.device("cpu"))
        for update_ema in (False, True):
            for update_bn in (False, True):
                model.eval()
                with patch("src.pipelines.v3_finetuning.forward_v3_page") as forward:
                    forward_finetune_page(v3, None, {"images": torch.ones(2, 4)},
                                          update_bn_stats=update_bn, update_codebook=update_ema)
                self.assertTrue(model.training)
                self.assertEqual(model[1].training, update_bn)
                self.assertEqual(forward.call_args.kwargs["freeze_codebook"], not update_ema)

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
