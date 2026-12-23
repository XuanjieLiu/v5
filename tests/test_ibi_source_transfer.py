"""Check the source-only state boundary for HexDigits IBI adaptation."""
import sys
import unittest
from pathlib import Path
from tempfile import TemporaryDirectory
from types import SimpleNamespace
from unittest.mock import patch

import torch
from torch import nn

from src.adapt import evaluate_content_recognition
from src.finetune_v3 import build_finetune_model, resolve_finetune_config
from src.v3_wrapper import dump_yaml, load_yaml


def tiny_backbone(*_):
    model = nn.Module()
    model.encoder = nn.BatchNorm1d(2)
    model.decoder = nn.Linear(2, 2)
    model.vq = nn.Linear(2, 2)
    model.vq.register_buffer("ema_count", torch.tensor([1., 2.]))
    return model


class IBISourceTransferTest(unittest.TestCase):
    def test_strict_backbone_only_load_for_b_and_e(self):
        source = tiny_backbone()
        source.encoder.running_mean.fill_(3.)
        source.vq.ema_count.fill_(9.)
        factory = SimpleNamespace(get_model=tiny_backbone)
        with TemporaryDirectory() as folder, patch.dict(sys.modules, {"model.factory": factory}):
            run = Path(folder)
            config = resolve_finetune_config(load_yaml("configs/ibi_p0_hex_iid_full_s0_10k.yaml"))
            config.update(v3_config=str(run / "source.yaml"), v3_checkpoint=str(run / "source.pt"))
            for mode in ("reconstruction", "labels"):
                with self.subTest(mode=mode):
                    dump_yaml({"model_config": {"n_fragments": 16}, "hex_source_control": mode,
                               "dataloader": "hex_digits_dataloader"}, config["v3_config"])
                    state = {"model": source.state_dict(), "hex_source_control": mode, "epoch": 59}
                    if mode == "labels":
                        state["factor_heads"] = {"content.weight": torch.ones(16, 2),
                                                 "style.weight": torch.ones(8, 2)}
                    torch.save(state, config["v3_checkpoint"])
                    v3, params = build_finetune_model(config, run, torch.device("cpu"))
                    torch.testing.assert_close(v3.model.state_dict(), source.state_dict(), rtol=0, atol=0)
                    self.assertEqual({id(p) for p in params},
                                     {id(p) for m in (v3.model.encoder, v3.model.decoder)
                                      for p in m.parameters()})
                    self.assertTrue(v3.freeze_codebook)
                    self.assertFalse(any(p.requires_grad for p in v3.model.vq.parameters()))
                    del state["model"]["encoder.running_mean"]
                    torch.save(state, config["v3_checkpoint"])
                    with self.assertRaises(RuntimeError):
                        build_finetune_model(config, run, torch.device("cpu"))

    def test_weak_source_dictionary_does_not_hide_current_one_to_one(self):
        class Items(list):
            style_to_idx = {"pink": 0, "black": 1}
            styles = ["pink"]

        items = Items([{"images": torch.eye(2), "content_labels": torch.arange(2),
                        "style_labels": torch.zeros(2, dtype=torch.long),
                        "page_path": "01_pink.png", "style_name": "pink"}])
        model = tiny_backbone()
        model.vq.register_buffer("codebook", torch.eye(2))
        v3 = SimpleNamespace(model=model, device=torch.device("cpu"),
                             encode_and_quantize=lambda x, **kw: (None, None, None, x.argmax(-1), None))
        result = evaluate_content_recognition(
            v3, "unused", {0: 0, 1: 1}, fixed_code_to_label={0: 0, 1: 0},
            batch_size=1, fragment_len=1, content_symbols="01", operation_label_count=2,
            page_loader=torch.utils.data.DataLoader(items), report_fixed_cells=True)
        self.assertEqual(result["fixed_all_accuracy"], .5)
        self.assertEqual(result["all_accuracy"], 1.)
        self.assertEqual(result["oracle_one_to_one_accuracy"], 1.)
        self.assertEqual(result["code_purity"], 1.)
        self.assertEqual(result["fixed_by_cell"]["pink"][1]["correct"], 0)
        self.assertEqual(result["remapped_by_parity"]["even"]["code_label_counts"], [[1, 0], [0, 0]])
        for parity in ("even", "odd"):
            self.assertEqual(result["remapped_by_parity"][parity]["count"], 1)
            self.assertEqual(result["remapped_by_parity"][parity]["oracle_one_to_one_accuracy"], 1.)
