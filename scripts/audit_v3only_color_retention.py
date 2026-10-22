"""Read-only V3-only acceptance and encoder/decoder/BN counterfactuals.

Run with PYTHONPATH=. inside a SLURM GPU allocation. BN recalibration updates
temporary buffers only, on train/adapt pages, and never saves a checkpoint.
"""
from __future__ import annotations

import argparse
import json
import os
import random
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import torch
import torch.nn.functional as F

from src.data import V3PageDataset
from src.v3_wrapper import FrozenV3, load_yaml, prepend_sys_path


def dump(path, value):
    path.write_text(json.dumps(value, indent=2, allow_nan=False) + "\n")


def balanced_pages(path, pages, seed):
    dataset = V3PageDataset(path, fragment_len=32, n_fragments=16,
                            deterministic=True, sample_seed=0,
                            content_symbols="0123456789abcdef")
    styles = sorted({r.style for r in dataset.page_index.records})
    images, paths = [], []
    rng = random.Random(seed)
    for style in styles:
        candidates = [i for i, r in enumerate(dataset.page_index.records) if r.style == style]
        for i in rng.sample(candidates, pages):
            item = dataset[i]
            order = item["content_labels"].argsort()
            assert item["content_labels"][order].tolist() == list(range(16))
            images.append(item["images"][order])
            paths.append(str(dataset.page_index.records[i].path.resolve()))
    assert len(styles) == 8
    return {"images": torch.stack(images), "styles": styles, "paths": paths}


@torch.no_grad()
def encode(v3, data):
    outputs = {name: [] for name in ("style", "content", "indices", "recon", "decoder_style")}
    for images in data["images"].split(8):
        _, s, c, indices, _ = v3.encode_and_quantize(images.cuda(), freeze_codebook=True)
        values = (s, c, indices, v3.reconstruct(c, s), v3.model.decoder_style_input(s))
        for name, value in zip(outputs, values):
            outputs[name].append(value.cpu())
    return {name: torch.cat(values) for name, values in outputs.items()}


@torch.no_grad()
def decode(v3, c, s):
    return torch.cat([v3.reconstruct(a.cuda(), b.cuda()).cpu()
                      for a, b in zip(c.split(8), s.split(8))])


def colors(data, recon):
    from utils.foreground_color import ForegroundColorAccumulator, fragment_color_metrics
    assert recon.shape == data["images"].shape and torch.isfinite(recon).all()
    styles = data["styles"]
    pages = len(recon) // len(styles)
    ids = torch.arange(len(styles)).repeat_interleave(pages)[:, None].expand(-1, 16)
    acc = ForegroundColorAccumulator(styles)
    acc.update(data["images"], recon, ids)
    result = acc.result()
    mask = fragment_color_metrics(data["images"], recon)["mask"].reshape(len(recon), 16, 1, 48, 32)
    denom = mask.sum((-1, -2)).clamp_min(1)
    means = [((((v + 1) / 2) * mask).sum((-1, -2)) / denom)
             for v in (data["images"], recon)]
    result["mse"] = F.mse_loss(data["images"], recon).item()
    result["out_of_range_fraction"] = ((recon < -1) | (recon > 1)).float().mean().item()
    for i, style in enumerate(styles):
        sl = slice(i * pages, (i + 1) * pages)
        result["per_style"][style].update(
            input_rgb=means[0][sl].mean((0, 1)).tolist(),
            reconstructed_rgb=means[1][sl].mean((0, 1)).tolist(),
        )
    return result


def geometry(src_train, ood_train, src_val, ood_val, initial_src_train, names, pages):
    def group(encoded):
        return encoded["decoder_style"].reshape(8, pages * 16, -1)
    old, new = group(src_train), group(ood_train)
    old_val, new_val = group(src_val), group(ood_val)
    centers = torch.cat([old.mean(1), new.mean(1)])
    samples = torch.cat([old_val, new_val])
    distances = torch.cdist(samples, centers)
    nearest = distances.argmin(-1)
    truth = torch.arange(16)[:, None]
    radii = (samples - centers[:, None]).norm(dim=-1).mean(1)
    cross = torch.cdist(centers[8:], centers[:8])
    initial_centers = group(initial_src_train).mean(1)
    cross_initial = torch.cdist(centers[8:], initial_centers)
    result = {
        "source_styles": names[0], "ood_styles": names[1],
        "heldout_16_style_nearest_centroid_accuracy": (nearest == truth).float().mean().item(),
        "heldout_source_style_accuracy": (nearest[:8] == truth[:8]).float().mean().item(),
        "heldout_ood_style_accuracy": (nearest[8:] == truth[8:]).float().mean().item(),
        "ood_to_current_source_centroid_l2": cross.tolist(),
        "ood_to_initial_source_centroid_l2": cross_initial.tolist(),
        "current_source_heldout_radius": radii[:8].tolist(),
        "current_ood_heldout_radius": radii[8:].tolist(), "per_ood_style": {},
    }
    for i, style in enumerate(names[1]):
        j = int(cross[i].argmin())
        ji = int(cross_initial[i].argmin())
        result["per_ood_style"][style] = {
            "nearest_current_old_style": names[0][j], "centroid_distance": cross[i, j].item(),
            "distance_over_max_within_radius": (cross[i, j] / torch.maximum(radii[j], radii[8+i]).clamp_min(1e-8)).item(),
            "nearest_initial_old_style": names[0][ji], "distance_to_initial_old_center": cross_initial[i, ji].item(),
        }
    return result


def swap_bn(model, state, prefix):
    with torch.no_grad():
        for name, value in model.named_buffers():
            if name.startswith(prefix) and name.endswith(("running_mean", "running_var", "num_batches_tracked")):
                value.copy_(state[name])


@torch.no_grad()
def recalibrate(v3, images, scope, seed):
    """Cumulative BN moments from balanced mixed train/adapt batches, no gradients."""
    v3.model.eval()
    selected = []
    for name, module in v3.model.named_modules():
        if isinstance(module, torch.nn.modules.batchnorm._BatchNorm) and (
                scope == "both" or name.startswith(scope + ".")):
            selected.append((module, module.momentum))
            module.reset_running_stats()
            module.momentum = None
            module.train()
    generator = torch.Generator().manual_seed(seed)
    for _ in range(2):
        order = torch.randperm(len(images), generator=generator)
        for batch in images[order].split(32):
            _, s, c, _, _ = v3.encode_and_quantize(batch.cuda(), freeze_codebook=True)
            v3.reconstruct(c, s)
    for module, momentum in selected:
        module.momentum = momentum
    v3.model.eval()


def plot_examples(path, data, variants, title):
    pages = len(data["images"]) // 8
    fig, axes = plt.subplots(8, len(variants) + 1, figsize=(2.1 * (len(variants) + 1), 12))
    for i, style in enumerate(data["styles"]):
        for j, (label, images) in enumerate([("Observed", data["images"])] + list(variants.items())):
            axes[i, j].imshow(((images[i*pages, 2].clamp(-1, 1) + 1) / 2).permute(1, 2, 0))
            axes[i, j].set_xticks([])
            axes[i, j].set_yticks([])
            if i == 0:
                axes[i, j].set_title(label, fontsize=11)
            if j == 0:
                axes[i, j].set_ylabel(style, fontsize=12)
    fig.suptitle(title + "\nFixed digit 2 examples; quantitative metrics use every fragment", fontsize=13)
    fig.tight_layout(rect=(0, 0, 1, .96))
    fig.savefig(path, dpi=160)
    plt.close(fig)


def acceptance(run, initial, records):
    summary = json.loads((run / "adaptation_summary.json").read_text())
    rows = [json.loads(line) for line in (run / "metrics.jsonl").read_text().splitlines()]
    assert [r["step"] for r in rows] == [0, 1] + list(range(250, 10001, 250))
    assert all(r["codebook_max_abs_drift"] == r["vq_grad_norm"] == 0 for r in rows)
    for row in rows[1:]:
        parts = [row[f"optim_weighted_{name}_loss"] for name in ("recon", "content", "style", "sample", "fragment", "commit")]
        assert np.isfinite(parts).all()
        assert np.isclose(sum(parts), row["optim_loss"], rtol=1e-5, atol=1e-6)
    for filename in ("best_1.pt", "latest.pt"):
        checkpoint = torch.load(run / filename, map_location="cpu")
        assert "addition_model" not in checkpoint
        assert all(torch.equal(v, checkpoint["v3_model"][key]) for key, v in initial.items() if key.startswith("vq."))
    best_step = summary["best_step"]
    retained = [r for r in rows if r["step"] in (0, best_step, 10000)]
    records[run.name] = {"summary": summary, "selected_metric_rows": retained, "row_count": len(rows),
                         "checkpoint_vq_exact_equality": True}


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--output", default="experiment_records/posthoc/20261021_v3only_color_retention")
    parser.add_argument("--figures", default="runs/posthoc/20261021_v3only_color_retention")
    parser.add_argument("--pages-per-style", type=int, default=16)
    args = parser.parse_args()
    assert os.environ.get("SLURM_JOB_ID") and torch.cuda.is_available(), "Use a SLURM GPU"
    torch.set_num_threads(4)
    torch.manual_seed(20261021)
    root, figures = Path(args.output), Path(args.figures)
    root.mkdir(parents=True, exist_ok=True)
    figures.mkdir(parents=True, exist_ok=True)
    results = {"job": os.environ["SLURM_JOB_ID"], "pages_per_style": args.pages_per_style,
               "seed": 20261021, "states": {}, "formal_acceptance": {}}
    for arm in ("mean", "fragment"):
        run = Path(f"runs/20261021-0813__hex_rank2_v3only_ood_{arm}_s0_10k")
        config = load_yaml(run / "config.yaml")
        effective_config = run / "v3_effective_config.yaml"
        v3 = FrozenV3(config["v3_root"], effective_config, config["v3_checkpoint"],
                      torch.device("cuda"), trainable=False, freeze_codebook=True)
        initial = torch.load(config["v3_checkpoint"], map_location="cpu")["model"]
        v3.model.load_state_dict(initial, strict=True)
        v3.model.eval()
        with prepend_sys_path(v3.v3_root):
            from utils.foreground_color import ForegroundColorAccumulator  # noqa: F401
        acceptance(run, initial, results["formal_acceptance"])
        if arm == "mean":
            data = {key: balanced_pages(config[path], args.pages_per_style, 20261021)
                    for key, path in (("source_train", "source_mapping_dir"), ("ood_train", "ood_adapt_dir"),
                                      ("source", "source_replay_val_dir"), ("ood", "ood_val_dir"))}
            assert not set(data["source"]["styles"]) & set(data["ood"]["styles"])
            for x, y in (("source_train", "source"), ("ood_train", "ood")):
                assert not set(data[x]["paths"]) & set(data[y]["paths"])
            dump(root / "sample_manifest.json", {k: {x: y for x, y in v.items() if x != "images"} for k, v in data.items()})
        original = {key: encode(v3, value) for key, value in data.items()}
        results["states"][arm + "_initial"] = {
            domain: colors(data[domain], original[domain]["recon"]) for domain in ("source", "ood")}
        results["states"][arm + "_initial"]["geometry"] = geometry(
            original["source_train"], original["ood_train"], original["source"], original["ood"],
            original["source_train"], (data["source"]["styles"], data["ood"]["styles"]), args.pages_per_style)
        for stage, filename in (("best", "best_1.pt"), ("final", "latest.pt")):
            tag = arm + "_" + stage
            checkpoint = torch.load(run / filename, map_location="cpu")
            state = checkpoint["v3_model"]
            v3.model.load_state_dict(state, strict=True)
            v3.model.eval()
            current = {key: encode(v3, value) for key, value in data.items()}
            result = {"step": checkpoint["step"], "probes": {d: {} for d in ("source", "ood")},
                      "geometry": geometry(current["source_train"], current["ood_train"],
                                           current["source"], current["ood"], original["source_train"],
                                           (data["source"]["styles"], data["ood"]["styles"]), args.pages_per_style)}
            examples = {}
            for domain in ("source", "ood"):
                c0, s0 = original[domain]["content"], original[domain]["style"]
                st = current[domain]["style"]
                variants = {"D0_s0": original[domain]["recon"], "normal": current[domain]["recon"],
                            "Dt_st_fixed_c0": decode(v3, c0, st), "Dt_s0_fixed_c0": decode(v3, c0, s0)}
                v3.model.load_state_dict(initial)
                variants["D0_st_fixed_c0"] = decode(v3, c0, st)
                swap_bn(v3.model, state, "decoder.")
                variants["D0_current_decoder_BN_s0"] = decode(v3, c0, s0)
                v3.model.load_state_dict(initial)
                swap_bn(v3.model, state, "encoder.")
                variants["E0_current_encoder_BN_D0"] = encode(v3, data[domain])["recon"]
                v3.model.load_state_dict(state)
                swap_bn(v3.model, initial, "decoder.")
                variants["Dt_initial_decoder_BN_st"] = decode(v3, c0, st)
                variants["Dt_initial_decoder_BN_s0"] = decode(v3, c0, s0)
                v3.model.load_state_dict(state)
                swap_bn(v3.model, initial, "encoder.")
                enc_bn = encode(v3, data[domain])
                variants["Et_initial_encoder_BN_Dt"] = enc_bn["recon"]
                v3.model.load_state_dict(state)
                v3.model.eval()
                result["probes"][domain].update({key: colors(data[domain], value) for key, value in variants.items()})
                result[domain + "_assignment_vs_initial"] = (current[domain]["indices"] == original[domain]["indices"]).float().mean().item()
                examples[domain] = {"Initial": variants["D0_s0"], "Adapted": variants["normal"],
                                    "Initial style\nAdapted decoder": variants["Dt_s0_fixed_c0"],
                                    "Adapted style\nInitial decoder": variants["D0_st_fixed_c0"]}
            calibration = torch.cat([data["source_train"]["images"], data["ood_train"]["images"]])
            for scope in ("encoder", "decoder", "both"):
                v3.model.load_state_dict(state)
                recalibrate(v3, calibration, scope, 20261021)
                assert all(torch.equal(p.cpu(), state[name]) for name, p in v3.model.named_parameters())
                assert all(torch.equal(v.cpu(), state[key]) for key, v in v3.model.state_dict().items() if key.startswith("vq."))
                for domain in ("source", "ood"):
                    after = encode(v3, data[domain])
                    result["probes"][domain]["mixed_calibrated_" + scope + "_BN"] = colors(data[domain], after["recon"])
                    result["probes"][domain]["mixed_calibrated_" + scope + "_BN"]["assignment_vs_current"] = (
                        after["indices"] == current[domain]["indices"]).float().mean().item()
                    if scope == "both":
                        examples[domain]["Mixed-calibrated BN\nNo weight changes"] = after["recon"]
            v3.model.load_state_dict(state)
            v3.model.eval()
            assert all(torch.equal(v.cpu(), state[k]) for k, v in v3.model.state_dict().items())
            assert all(p.grad is None for p in v3.model.parameters())
            for domain in ("source", "ood"):
                plot_examples(figures / f"{tag}_{domain}_counterfactuals.png", data[domain], examples[domain], f"{tag}: {domain} color retention")
            results["states"][tag] = result
            dump(root / "audit.json", results)
            print(tag, {d: {k: round(v["foreground_chroma_rmse"], 5) for k, v in result["probes"][d].items()} for d in ("source", "ood")}, flush=True)
        del v3, checkpoint, state
        torch.cuda.empty_cache()
    print("PASS: exact frozen VQ, complete runs, balanced/disjoint samples, no persistent state changes", flush=True)


if __name__ == "__main__":
    main()
