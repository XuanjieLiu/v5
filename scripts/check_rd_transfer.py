"""SLURM-only RD checkpoint compatibility and three-protocol CUDA preflight."""
import copy
import json
import os
from pathlib import Path
import sys
import tempfile

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

import torch
from src.finetune_v3 import build_finetune_model, resolve_finetune_config
from src.finetune_content import prepare, resolve_config
from src.pipelines.v3_finetuning import make_random_style_finetune_loader, forward_finetune_page
from src.pipelines.content_expansion import build_model, page_loader, forward_domains, update_image_ema
from src.train import build_v3_loss, grad_global_norm, setup_seed
from src.v3_wrapper import load_yaml


def main():
    if not os.environ.get("SLURM_JOB_ID") or not torch.cuda.is_available():
        raise RuntimeError("SLURM GPU required")
    torch.set_num_threads(4)
    source = ROOT.parent / "variance-versus-invariance/logs/20261120-0935__VVI-IBI-RD-HEX-RANK2-LR1E4-S0"
    source_checkpoint = source / "cp_best_validation_loss_epoch186.pt"
    manifest = json.loads((ROOT / "configs/ibi/rd_source_age_campaign.json").read_text())
    checks = []
    with tempfile.TemporaryDirectory(prefix="rd-transfer-smoke-", dir=ROOT / "runs") as temp:
        for arm in [a for a in manifest["arms"] if a["epoch"] == 0]:
            config = load_yaml(ROOT / arm["config"])
            config.update(v3_config=str(source / "config.yaml"), v3_checkpoint=str(source_checkpoint), num_workers=0)
            directory = Path(temp) / arm["task"]
            directory.mkdir()
            setup_seed(config["seed"])
            if arm["task"] == "newstyle":
                config = resolve_finetune_config(config)
                v3, params = build_finetune_model(config, directory, torch.device("cuda"))
                loader = make_random_style_finetune_loader(config, Path(config["ood_adapt_dir"]), training=True)
                images = next(iter(loader))
                forward = lambda: forward_finetune_page(v3, loss_fn, images)
            else:
                config["expanded_checkpoint"] = str(directory / "expanded_initial.pt")
                config = resolve_config(config)
                prepare(config)
                v3, params = build_model(config, directory, torch.device("cuda"))
                new = next(iter(page_loader(config, "new", "train", train=True)))
                old = next(iter(page_loader(config, "old", "train", train=True)))
            assert "representation_distillation" not in v3.config
            loss_fn = build_v3_loss(v3, include_rank=False)
            assert type(loss_fn).__name__ == "V3Loss" and not loss_fn.rank_enabled
            original_vq = copy.deepcopy(v3.model.vq.state_dict())
            optimizer = torch.optim.AdamW(params, lr=1e-4, weight_decay=.01)
            for step in range(10):
                optimizer.zero_grad(set_to_none=True)
                if arm["task"] == "newstyle":
                    result = forward()
                    total = result.losses["total_loss"]
                    expected = result.losses["recon_loss"] + .1 * result.losses["commit_loss"]
                else:
                    total, new_output, old_output = forward_domains(v3, loss_fn, new["images"], old["images"], forward_mode="mixed")
                    expected = sum(r.losses["recon_loss"] + .1 * r.losses["commit_loss"] for r in (new_output, old_output))
                torch.testing.assert_close(total, expected)
                assert torch.isfinite(total)
                total.backward()
                enc = grad_global_norm(v3.model.encoder.parameters())
                dec = grad_global_norm(v3.model.decoder.parameters())
                assert enc > 0 and dec > 0
                assert grad_global_norm(v3.model.vq.parameters()) == 0
                optimizer.step()
                if arm["task"] != "newstyle":
                    update_image_ema(v3, new_output, old_output)
            drift = max(float((value.cpu() - original_vq[k].cpu()).abs().max())
                        for k, value in v3.model.vq.state_dict().items() if value.dtype.is_floating_point)
            assert (drift == 0) == (arm["task"] == "newstyle")
            checks.append(dict(task=arm["task"], steps=10, final_loss=float(total.detach()),
                               encoder_grad=enc, decoder_grad=dec, vq_drift=drift,
                               objective="recon + .1 commit; matched replay where applicable"))
            del v3, optimizer, params, loss_fn
            torch.cuda.empty_cache()
    output = ROOT / "runs/campaigns/20261121_rd_source_age"
    output.mkdir(parents=True, exist_ok=True)
    (output / "preflight.json").write_text(json.dumps(dict(checks=checks, smoke_deleted=not Path(temp).exists()), indent=2))
    print("RD_TRANSFER_PREFLIGHT_PASS", checks, flush=True)


if __name__ == "__main__":
    main()
