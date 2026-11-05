"""SSCE acceptance, read-only joint visuals, BN probes, and disposable EMA probes."""
from contextlib import contextmanager
import csv
import json
import os
from pathlib import Path
from tempfile import TemporaryDirectory

import numpy as np
import torch

from src.adapt import _state_snapshot, _max_state_drift
from src.content_expansion_eval import collect, maps_from_counts, score, joint_health, visuals
from src.pipelines.content_expansion import SYMBOLS, build_model, page_loader, forward_domains, update_image_ema
from src.pipelines.common import forward_v3_page
from src.train import build_v3_loss, setup_seed
from src.v3_wrapper import load_yaml, save_json


ROOT = Path(__file__).resolve().parents[1]
OUTPUT = ROOT / "experiment_records/posthoc/20261101_ssce_acceptance"


@contextmanager
def batch_statistics(v3):
    """Diagnostic only: use batch statistics WITHOUT writing any running buffers."""
    modules = [m for m in v3.model.modules() if isinstance(m, torch.nn.modules.batchnorm._BatchNorm)]
    settings = [(m.training, m.track_running_stats) for m in modules]
    for m in modules:
        m.train()
        m.track_running_stats = False
    try:
        yield
    finally:
        for m, (training, tracking) in zip(modules, settings):
            m.training = training
            m.track_running_stats = tracking


@torch.no_grad()
def bn_probe(v3, loss_fn, loader, offset, batch_stats):
    v3.eval()
    counts = np.zeros((22, 22), dtype=np.int64)
    mse, images_seen = 0.0, 0
    for batch in loader:
        images = batch["images"].to(v3.device)
        if batch_stats:
            with batch_statistics(v3):
                out = forward_v3_page(v3, images, loss_fn, freeze_codebook=True)
        else:
            out = forward_v3_page(v3, images, loss_fn, freeze_codebook=True)
        labels = batch["content_labels"].numpy().ravel() + offset
        codes = out.target_indices.cpu().numpy().ravel()
        np.add.at(counts, (labels, codes), 1)
        mse += float(out.losses["recon_loss"]) * images.numel()
        images_seen += images.numel()
    return {"counts": counts.tolist(), "recon_mse": mse / images_seen}


def conditional_style_information(observed):
    counts = np.stack([np.asarray(x) for x in observed["per_style_counts"].values()])
    # [style, true label, code]; mean I(code; style | label), in bits.
    scores = []
    for label in range(22):
        table = counts[:, label, :]
        if table.sum() == 0:
            continue
        p = table / table.sum()
        independent = p.sum(1, keepdims=True) * p.sum(0, keepdims=True)
        valid = p > 0
        scores.append(float((p[valid] * np.log2(p[valid] / independent[valid])).sum()))
    return float(np.mean(scores))


def summarize(payload):
    result = {"step": payload["step"]}
    for domain in ("old", "new"):
        test = payload[f"{domain}_test"]
        for key in ("accuracy", "hungarian_accuracy", "oracle_one_to_one", "code_purity", "label_purity"):
            result[f"{domain}_{key}"] = test[key]
        result[f"{domain}_recon"] = payload[domain]["losses"]["recon_loss"]
    result.update(joint_oracle=payload["joint_test"]["oracle_one_to_one"],
                  active_codes=payload["joint_test"]["active_codes"],
                  mlccr=payload["mapping"]["mlccr_all"])
    return result


def main():
    assert os.environ.get("SLURM_JOB_ID") and torch.cuda.is_available()
    torch.set_num_threads(4)
    OUTPUT.mkdir(parents=True, exist_ok=True)
    results, table = {}, []
    for replay in (0, 1):
        for structure in (0, 1):
            alias = f"R{replay}V{structure}"
            run = ROOT / "runs" / f"20261031-1525__hex_rank2_newcontent_k22_replay{replay}_v3loss{structure}_s0_10k"
            config = load_yaml(run / "config.yaml")
            summary = json.loads((run / "adaptation_summary.json").read_text())
            rows = [json.loads(s) for s in (run / "metrics.jsonl").read_text().splitlines()]
            assert [r["step"] for r in rows] == [0, 1, *range(250, 10001, 250)]
            assert "Completed 10000 steps" in (run / "train.log").read_text()
            result = {"run": run.name, "states": {}, "bn_probes": {},
                      "low_usage_evaluations": [], "posthoc_note": "No optimization; original checkpoints/metrics unchanged"}
            for row in rows:
                payload = json.loads((run / "diagnostics" / f"step_{row['step']:08d}.json").read_text())
                unused = np.flatnonzero(np.asarray(payload["joint"]["counts"]).sum(0) == 0).tolist()
                if unused:
                    result["low_usage_evaluations"].append({"step": row["step"], "unused_val_codes": unused})
                if row["step"]:
                    assert np.isclose(row["optim_loss"], row["optim_new_total_loss"] + row["optim_weighted_old_loss"])
            with TemporaryDirectory(prefix="ssce_audit_") as tmp:
                v3, _ = build_model(config, Path(tmp), torch.device("cuda"))
                loss_fn = build_v3_loss(v3, include_rank=False)
                calibration = {d: page_loader(config, d, "train", pages_per_style=config["mapping_pages_per_style"])
                               for d in ("new", "old")}
                validation = {d: page_loader(config, d, "val", pages_per_style=config["val_pages_per_style"])
                              for d in ("new", "old")}
                for state in ("baseline", "best", "final"):
                    print("EVALUATE", alias, state, flush=True)
                    path = ROOT / config["expanded_checkpoint"] if state == "baseline" else run / ("best_1.pt" if state == "best" else "latest.pt")
                    ck = torch.load(path, map_location="cpu", weights_only=False)
                    weights = ck["model" if state == "baseline" else "v3_model"]
                    v3.model.load_state_dict(weights, strict=True)
                    del ck, weights
                    v3.eval()
                    snapshot = _state_snapshot(v3.model)
                    observed = {d: collect(v3, loss_fn, calibration[d], 16 if d == "new" else 0) for d in ("new", "old")}
                    mapping = maps_from_counts(np.asarray(observed["new"]["counts"]) + np.asarray(observed["old"]["counts"]))
                    payload = summary[state]
                    assert mapping == payload["mapping"]
                    measured = {d: collect(v3, loss_fn, validation[d], 16 if d == "new" else 0) for d in ("new", "old")}
                    assert joint_health(measured["old"], measured["new"])["counts"] == payload["joint"]["counts"]
                    for d in ("new", "old"):
                        assert score(measured[d], mapping)["accuracy"] == payload[d]["accuracy"]
                    tag = "baseline" if state == "baseline" else f"{state}_step_{payload['step']:08d}"
                    visuals(v3, validation, payload, run, tag)
                    assert _max_state_drift(v3.model, snapshot) == 0
                    assert all(p.grad is None for p in v3.model.parameters())
                    record = {"arm": alias, "state": state, **summarize(payload)}
                    table.append(record)
                    result["states"][state] = {**record,
                        "unused_test_codes": np.flatnonzero(np.asarray(payload["joint_test"]["counts"]).sum(0) == 0).tolist(),
                        "code_to_label": [SYMBOLS[k] if k >= 0 else None for k in mapping["code_to_label"]],
                        "ema_counts": v3.model.vq._codebook.cluster_size.cpu().tolist(),
                        "conditional_style_information_bits": {d: conditional_style_information(measured[d]) for d in measured}}
                    print(json.dumps(record), flush=True)
                    # Checkpoint probes use fixed validation pages. This is not a
                    # deployable test protocol: batch statistics know the domain.
                    if state != "baseline":
                        cfg = {**config, "eval_batch_size": 16}
                        loaders = {d: page_loader(cfg, d, "val", pages_per_style=16) for d in ("new", "old")}
                        probes = {}
                        for flag in (False, True):
                            values = {d: bn_probe(v3, loss_fn, loaders[d], 16 if d == "new" else 0, flag) for d in ("new", "old")}
                            probes["batch_stats" if flag else "running_stats"] = {
                                "new_recon": values["new"]["recon_mse"], "old_recon": values["old"]["recon_mse"],
                                "joint_oracle": joint_health(values["old"], values["new"])["oracle_one_to_one"]}
                        result["bn_probes"][state] = probes
                        assert _max_state_drift(v3.model, snapshot) == 0
                        print("BN_PROBE", alias, state, json.dumps(probes), flush=True)
                    del snapshot
                # Disposable clone continuation: 8 image-EMA updates, NO optimizer
                # steps. These reset observations are NOT historical reset counts.
                config["num_workers"] = 0
                setup_seed(0)
                new_loader = iter(page_loader(config, "new", "train", train=True))
                old_loader = iter(page_loader(config, "old", "train", train=True)) if replay else None
                cb = v3.model.vq._codebook
                replace = cb.replace
                events = []
                current_step = [0]
                def record_reset(batch_samples, batch_mask):
                    events.append({"probe_step": current_step[0], "codes": batch_mask[0].nonzero().flatten().cpu().tolist()})
                    return replace(batch_samples, batch_mask)
                cb.replace = record_reset
                try:
                    with torch.no_grad():
                        for step in range(8):
                            current_step[0] = step + 1
                            old_batch = next(old_loader)["images"] if old_loader is not None else None
                            _, new, old = forward_domains(v3, loss_fn, next(new_loader)["images"], old_batch)
                            update_image_ema(v3, new, old)
                finally:
                    del cb.replace
                result["disposable_ema_probe"] = {"updates": 8, "optimizer_steps": 0, "reset_events": events}
                print("EMA_PROBE", alias, json.dumps(events), flush=True)
                del v3
                torch.cuda.empty_cache()
            results[alias] = result
            save_json({"job": os.environ["SLURM_JOB_ID"], "runs": results}, OUTPUT / "audit.json")
    with (OUTPUT / "comparison.csv").open("w", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=list(table[0]))
        writer.writeheader()
        writer.writerows(table)
    print("SSCE_ACCEPTANCE_PASS", OUTPUT, flush=True)


if __name__ == "__main__":
    main()
