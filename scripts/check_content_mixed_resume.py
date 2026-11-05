"""Compute-only preflight of real K22 continuation and single mixed-image BN."""
import os
from pathlib import Path
from tempfile import TemporaryDirectory

import numpy as np
import torch

from src.adapt import _state_snapshot, _max_state_drift, sha256_file
from src.content_expansion_eval import collect, maps_from_counts, score, joint_health, visuals
from src.finetune_content import resolve_config, restore_continuation
from src.pipelines.content_expansion import build_model, page_loader, forward_domains, update_image_ema
from src.train import build_v3_loss, grad_global_norm, setup_seed
from src.v3_wrapper import load_yaml, save_json


ROOT = Path(__file__).resolve().parents[1]
OUTPUT = ROOT / "experiment_records/posthoc/20261101_ssce_mixed_resume_preflight"


def main():
    assert os.environ.get("SLURM_JOB_ID") and torch.cuda.is_available()
    torch.set_num_threads(4)
    OUTPUT.mkdir(parents=True, exist_ok=True)
    checks = []
    for weight in (0, 1):
        cfg = resolve_config(load_yaml(ROOT / f"configs/hex_rank2_newcontent_k22_mixed_replay1_v3loss{weight}_cont40k.yaml"))
        cfg["num_workers"] = 0
        setup_seed(cfg["seed"])
        with TemporaryDirectory(prefix="ssce_mixed_") as temp:
            directory = Path(temp)
            (directory / "vis").mkdir()
            v3, parameters = build_model(cfg, directory, torch.device("cuda"))
            loss_fn = build_v3_loss(v3, include_rank=False)
            optimizer = torch.optim.AdamW(parameters, lr=cfg["learning_rate"], weight_decay=cfg["weight_decay"])
            step, best = restore_continuation(cfg, v3, optimizer, directory)
            assert step == 10000
            parent = torch.load(ROOT / cfg["resume_checkpoint"], map_location="cpu", weights_only=False)
            assert _max_state_drift(v3.model, parent["v3_model"]) == 0
            for group in optimizer.state_dict()["param_groups"]:
                assert group["lr"] == cfg["learning_rate"]
            for idx, state in optimizer.state_dict()["state"].items():
                for key, value in state.items():
                    assert torch.equal(value.cpu(), parent["optimizer"]["state"][idx][key].cpu())
            del parent
            new_batches = iter(page_loader(cfg, "new", "train", train=True))
            old_batches = iter(page_loader(cfg, "old", "train", train=True))
            counts, quantizer_commitments = {}, []
            handles = []
            def count(name):
                def hook(*args):
                    counts[name] = counts.get(name, 0) + 1
                return hook
            for name in ("encoder", "decoder"):
                handles.append(getattr(v3.model, name).register_forward_hook(count(name)))
            for name, module in v3.model.named_modules():
                if isinstance(module, torch.nn.modules.batchnorm._BatchNorm):
                    handles.append(module.register_forward_hook(count("bn:" + name)))
            handles.append(v3.model.vq.register_forward_hook(lambda m, i, o: quantizer_commitments.append(o[2].detach())))
            losses = []
            try:
                for index in range(10):
                    optimizer.zero_grad(set_to_none=True)
                    counts.clear()
                    quantizer_commitments.clear()
                    bn = {name: int(m.num_batches_tracked) for name, m in v3.model.named_modules()
                          if isinstance(m, torch.nn.modules.batchnorm._BatchNorm)}
                    before_vq = _state_snapshot(v3.model.vq)
                    total, new, old = forward_domains(v3, loss_fn, next(new_batches)["images"],
                                                      next(old_batches)["images"], forward_mode="mixed")
                    assert counts["encoder"] == counts["decoder"] == 1
                    assert all(n == 1 for k, n in counts.items() if k.startswith("bn:"))
                    assert len(quantizer_commitments) == 1
                    assert torch.allclose((new.commitment + old.commitment) / 2, quantizer_commitments[0], rtol=1e-5, atol=1e-6)
                    assert _max_state_drift(v3.model.vq, before_vq) == 0
                    assert new.raw_content.shape[:2] == (64, 6)
                    assert old.raw_content.shape[:2] == (24, 16)
                    for output in (new, old):
                        assert all(bool(torch.isfinite(x).all()) for x in output.losses.values())
                        expected = output.losses["recon_loss"] + .1 * output.losses["commit_loss"] + weight * output.losses["v3_loss"]
                        assert torch.allclose(output.losses["total_loss"], expected, atol=1e-6)
                    assert torch.allclose(total, new.losses["total_loss"] + old.losses["total_loss"])
                    total.backward()
                    grads = {name: grad_global_norm(getattr(v3.model, name).parameters())
                             for name in ("encoder", "decoder", "vq")}
                    assert grads["encoder"] > 0 and grads["decoder"] > 0 and grads["vq"] == 0
                    update_image_ema(v3, new, old)
                    assert _max_state_drift(v3.model.vq, before_vq) > 0
                    optimizer.step()
                    for name, m in v3.model.named_modules():
                        if name in bn:
                            # Upstream defines bn_c/bn_s but does not call them.
                            assert int(m.num_batches_tracked) == bn[name] + counts.get("bn:" + name, 0), name
                    losses.append({"step": step + index + 1, "total": float(total.detach()),
                                   "new_recon": float(new.losses["recon_loss"].detach()),
                                   "old_recon": float(old.losses["recon_loss"].detach()), "grads": grads})
            finally:
                for handle in handles:
                    handle.remove()
            assert {int(s["step"]) for s in optimizer.state.values()} == {10010}
            optimizer.zero_grad(set_to_none=True)
            snapshot = _state_snapshot(v3.model)
            loaders = {d: page_loader(cfg, d, "val", pages_per_style=2) for d in ("new", "old")}
            measured = {d: collect(v3, loss_fn, loaders[d], 16 if d == "new" else 0) for d in loaders}
            mapping = maps_from_counts(np.asarray(measured["new"]["counts"]) + np.asarray(measured["old"]["counts"]))
            payload = {d: score(measured[d], mapping) for d in loaders}
            payload.update(mapping=mapping, joint=joint_health(measured["old"], measured["new"]))
            visuals(v3, loaders, payload, directory, "smoke")
            for name in ("joint_code_match", "joint_code_usage", "joint_reconstruction", "codebook_reconstruction"):
                assert (directory / "vis" / f"{name}_smoke.png").is_file()
            assert _max_state_drift(v3.model, snapshot) == 0
            assert all(p.grad is None for p in v3.model.parameters())
            checks.append(dict(v3_loss_weight=weight, start_step=step, end_step=10010,
                               parent_sha256=sha256_file(ROOT / cfg["resume_checkpoint"]),
                               restored_optimizer_exact=True, bn_updates_per_step=1,
                               inactive_bn=[name for name in bn if "bn:" + name not in counts],
                               full_batch_images=768, inherited_best_objective=best, losses=losses,
                               eval_state_drift=0, joint_matrix_shape=[22, 22]))
            print("MIXED_RESUME_ARM_PASS", weight, losses[-1], flush=True)
            del v3, optimizer, parameters, snapshot
            torch.cuda.empty_cache()
    save_json({"job_id": os.environ["SLURM_JOB_ID"], "checks": checks}, OUTPUT / "checks.json")
    print("MIXED_RESUME_PREFLIGHT_PASS", flush=True)


if __name__ == "__main__":
    main()
