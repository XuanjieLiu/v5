"""Read-only RANK2 style audit. Run from V5 with PYTHONPATH=. on a SLURM GPU.

Latent fitting optimizes temporary style tensors, never model parameters. Its
same-image result is an expressivity diagnostic, not adaptation/test evidence.
"""
from __future__ import annotations

import json
import os
import random
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import torch
import torch.nn.functional as F

from src.data import V3PageDataset
from src.v3_wrapper import FrozenV3, load_yaml, prepend_sys_path

ROOT = Path(__file__).resolve().parent
FIGURES = Path("runs/posthoc/20261018_rank2_style_audit")
RUN_A = Path("runs/20261017-1455__hex_rank2_codeRecon_adapt_v3w30_addw001_tgw1_recon3_s0_20k")
RUN_B = Path("runs/20261017-1455__hex_rank2_codeRecon_adapt_v3w30_addw001_tgw1_recon3_declr1e5_s0_20k")
PAGES = 16
SEED = 20261018


def dump(value, name):
    (ROOT / name).write_text(json.dumps(value, indent=2) + "\n")


def balanced_pages(path):
    dataset = V3PageDataset(path, fragment_len=32, n_fragments=16,
                            deterministic=True, sample_seed=0,
                            content_symbols="0123456789abcdef")
    names = sorted({r.style for r in dataset.page_index.records})
    rng = random.Random(SEED)
    samples, paths = [], []
    for style in names:
        candidates = [i for i, r in enumerate(dataset.page_index.records) if r.style == style]
        for i in rng.sample(candidates, PAGES):
            row = dataset[i]
            order = row["content_labels"].argsort()
            assert row["content_labels"][order].tolist() == list(range(16))
            samples.append(row["images"][order])
            paths.append(str(dataset.page_index.records[i].path.resolve()))
    return {"images": torch.stack(samples), "styles": names, "paths": paths}


@torch.no_grad()
def encode(v3, data):
    outputs = [[], [], [], []]
    for images in data["images"].split(8):
        _, style, content, indices, _ = v3.encode_and_quantize(images.cuda(), freeze_codebook=True)
        for target, value in zip(outputs, (style, content, indices, v3.reconstruct(content, style))):
            target.append(value.cpu())
    return dict(zip(("style", "content", "indices", "recon"), [torch.cat(v) for v in outputs]))


@torch.no_grad()
def decode(v3, content, style):
    return torch.cat([v3.reconstruct(c.cuda(), s.cuda()).cpu()
                      for c, s in zip(content.split(8), style.split(8))])


def color_report(images, recon, styles, pages=PAGES):
    from utils.foreground_color import ForegroundColorAccumulator, fragment_color_metrics
    acc = ForegroundColorAccumulator(styles)
    ids = torch.arange(len(styles)).repeat_interleave(pages)[:, None].expand(-1, 16)
    acc.update(images, recon, ids)
    out = acc.result()
    values = fragment_color_metrics(images, recon)
    mask = values["mask"].reshape(len(images), 16, 1, *images.shape[-2:])
    denom = mask.sum((-1, -2)).clamp_min(1)
    rgb_x = (((images + 1) / 2) * mask).sum((-1, -2)) / denom
    rgb_y = (((recon + 1) / 2) * mask).sum((-1, -2)) / denom
    out["mse"] = F.mse_loss(images, recon).item()
    for i, name in enumerate(styles):
        sl = slice(i * pages, (i + 1) * pages)
        out["per_style"][name].update(
            input_mean_rgb=rgb_x[sl].mean((0, 1)).tolist(),
            reconstruction_mean_rgb=rgb_y[sl].mean((0, 1)).tolist(),
            mse=F.mse_loss(images[sl], recon[sl]).item(),
        )
    return out


def geometry(source, seen, ood, source_names, ood_names, tag):
    # Compare in each checkpoint's own coordinate frame and decoder's page-mean space.
    s = source["style"].mean(1).reshape(8, PAGES, -1)
    t = seen["style"].mean(1).reshape(8, PAGES, -1)
    u = ood["style"].mean(1).reshape(8, PAGES, -1)
    centers = s.mean(1)
    distances = torch.cdist(u.flatten(0, 1), centers).reshape(8, PAGES, 8)
    cosine = F.normalize(u, dim=-1) @ F.normalize(centers, dim=-1).T
    within = torch.linalg.vector_norm(t - centers[:, None], dim=-1)
    centroid_dist = torch.cdist(u.mean(1), centers)
    result = {"source_names": source_names, "ood_names": ood_names,
              "centroid_l2": centroid_dist.tolist(),
              "source_centroid_l2": torch.cdist(centers, centers).tolist(),
              "seen_within_style_l2_mean": within.mean(1).tolist(), "per_style": {}}
    for i, name in enumerate(ood_names):
        nearest = int(centroid_dist[i].argmin())
        counts = torch.bincount(distances[i].argmin(-1), minlength=8)
        result["per_style"][name] = {
            "nearest_source_centroid": source_names[nearest],
            "centroid_l2": centroid_dist[i, nearest].item(),
            "mean_nearest_page_l2": distances[i].min(-1).values.mean().item(),
            "distance_over_source_within_radius": (centroid_dist[i, nearest] / within[nearest].mean().clamp_min(1e-8)).item(),
            "source_nearest_fraction": dict(zip(source_names, (counts / PAGES).tolist())),
            "cosine_nearest_source": source_names[int(cosine[i].mean(0).argmax())],
            "ood_page_style_spread_l2": torch.linalg.vector_norm(u[i] - u[i].mean(0), dim=-1).mean().item(),
        }
    fig, ax = plt.subplots(figsize=(10, 7))
    im = ax.imshow(centroid_dist, cmap="Blues")
    for i in range(8):
        for j in range(8):
            ax.text(j, i, f"{centroid_dist[i,j]:.1f}", ha="center", va="center", fontsize=13)
    ax.set_xticks(range(8), source_names, rotation=30)
    ax.set_yticks(range(8), ood_names)
    ax.set_title(f"{tag}: current page-mean style centroid L2 distance")
    fig.colorbar(im, ax=ax)
    fig.tight_layout()
    fig.savefig(FIGURES / f"{tag}_style_distances.png", dpi=170)
    plt.close(fig)
    return result, centers, distances.argmin(-1).flatten()


def bn_batch_mode(module):
    for sub in module.modules():
        if isinstance(sub, torch.nn.modules.batchnorm._BatchNorm):
            sub.train()


def restore_bn_buffers(model, state, prefix):
    with torch.no_grad():
        for name, buf in model.named_buffers():
            if name.startswith(prefix) and name.endswith(("running_mean", "running_var", "num_batches_tracked")):
                buf.copy_(state[name])


def latent_fit(v3, images, content, style, steps=200):
    # One free page-mean style vector per input page, no label/color loss.
    images, content = images.cuda(), content.cuda()
    initial = style.mean(1, keepdim=True).cuda()
    latent = initial.clone().requires_grad_()
    opt = torch.optim.Adam([latent], lr=0.03)
    history = []
    for step in range(steps):
        opt.zero_grad(set_to_none=True)
        prediction = v3.reconstruct(content, latent.expand(-1, 16, -1))
        loss = F.mse_loss(prediction, images)
        loss.backward()
        opt.step()
        if step % 25 == 0:
            history.append({"step": step, "mse": loss.item()})
    with torch.no_grad():
        prediction = v3.reconstruct(content, latent.expand(-1, 16, -1)).cpu()
    return prediction, {"steps": steps, "lr": 0.03, "history": history,
                        "mean_style_displacement_l2": (latent-initial).norm(dim=-1).mean().item()}


def image_grid(images, variants, styles, tag):
    fig, axes = plt.subplots(8, len(variants)+1, figsize=(2.1*(len(variants)+1), 12))
    for i, name in enumerate(styles):
        for j, (label, value) in enumerate([("Observed", images)] + list(variants.items())):
            axes[i,j].imshow(((value[i, 2].clamp(-1, 1)+1)/2).permute(1,2,0))
            axes[i,j].set_xticks([]); axes[i,j].set_yticks([])
            if i == 0:
                axes[i,j].set_title(label, fontsize=11)
            if j == 0:
                axes[i,j].set_ylabel(name, fontsize=12)
    fig.suptitle(f"{tag}\nTemporary probes; digit 2; content fixed except 'Correct content'", fontsize=11)
    fig.tight_layout(rect=(0, 0, 1, .96))
    fig.savefig(FIGURES / f"{tag}_counterfactuals.png", dpi=160, bbox_inches="tight")
    plt.close(fig)


def summarize_runs():
    records = {}
    for name, path in [("A", RUN_A), ("B", RUN_B)]:
        summary = json.loads((path / "adaptation_summary.json").read_text())
        best = json.loads((path / "best_1_evaluation.json").read_text())
        rows = [json.loads(l) for l in (path / "metrics.jsonl").read_text().splitlines()]
        assert [r["step"] for r in rows] == [1] + list(range(500, 20001, 500))
        record = {"run": path.name, "best_step": best["step"],
                  "codebook_drift": summary["codebook_drift"], "plus_drift": summary["plus_drift"],
                  "decoder_drift": summary["decoder_drift"], "states": {}}
        for state, obj in [("initial", summary["baseline"]), ("best", best), ("final", summary["final"])]:
            record["states"][state] = {
                split: {k: v for k,v in obj[split].items() if k in (
                    "operation_accuracy", "oracle_one_to_one_accuracy", "active_codes", "usage_perplexity", "per_style")}
                for split in ("ood_test", "seen_test")}
        record["metrics_at_steps"] = {str(r["step"]): {k:v for k,v in r.items() if k in (
            "val_au_accuracy", "source_val_au_accuracy", "val_triplet_self_recon_loss",
            "val_addition_number_accuracy", "val_addition_exact_code_accuracy", "label_majority_code_accuracy",
            "mlccr_16", "optim_loss", "val_objective", "source_val_v3_recon_loss")}
            for r in rows if r["step"] in (1, 10000, best["step"], 20000)}
        record["fixed_visual_colors"] = {}
        for p in sorted((path/"vis").glob("ood_visuals_*.json")):
            obj = json.loads(p.read_text())
            record["fixed_visual_colors"][obj["tag"]] = obj.get("foreground_color")
        records[name] = record
        print(name, "best", best["step"], {k:{x:y["operation_accuracy"] for x,y in v.items()}
                                          for k,v in record["states"].items()}, flush=True)
    dump(records, "acceptance.json")


def reference_colors():
    """Measure the old recon1 selected checkpoint on exactly the same pages."""
    assert os.environ.get("SLURM_JOB_ID") and torch.cuda.is_available()
    torch.set_num_threads(4)
    run = Path("runs/20261010-1014__hex_rank2_codeRecon_adapt_v3w30_addw001_tgw1_recon1_s0_10k")
    config = load_yaml(run/"config.yaml")
    v3 = FrozenV3(config["v3_root"],config["v3_config"],config["v3_checkpoint"],torch.device("cuda"),False,True)
    with prepend_sys_path(v3.v3_root):
        from utils.foreground_color import fragment_color_metrics  # noqa: F401
    checkpoint = torch.load(run/"best_1.pt",map_location="cpu")
    v3.model.load_state_dict(checkpoint["v3_model"]); v3.model.eval()
    result = {"run":run.name,"step":checkpoint["step"],"note":"Best-selected comparison, not matched duration/step."}
    for split,key in [("seen","source_replay_val_dir"),("ood","ood_val_dir")]:
        data = balanced_pages(config[key])
        enc = encode(v3,data)
        result[split] = color_report(data["images"],enc["recon"],data["styles"])
    dump(result,"recon1_reference.json")
    print("recon1 reference",{s:{k:result[s][k] for k in ("mse","foreground_rgb_mae","foreground_chroma_rmse")} for s in ("ood","seen")},flush=True)


def main():
    if not os.environ.get("SLURM_JOB_ID") or not torch.cuda.is_available():
        raise RuntimeError("This audit requires a SLURM CUDA allocation")
    torch.set_num_threads(4)
    torch.manual_seed(SEED)
    FIGURES.mkdir(parents=True, exist_ok=True)
    summarize_runs()
    config = load_yaml(RUN_A/"config.yaml")
    v3 = FrozenV3(config["v3_root"], config["v3_config"], config["v3_checkpoint"],
                  torch.device("cuda"), trainable=False, freeze_codebook=True)
    with prepend_sys_path(v3.v3_root):
        from utils.foreground_color import fragment_color_metrics  # noqa: F401
    initial = {k:v.cpu().clone() for k,v in v3.model.state_dict().items()}
    teacher = torch.load(config["source_plus_checkpoint"], map_location="cpu")["addition_model"]
    source = balanced_pages(config["source_replay_train_dir"])
    seen = balanced_pages(config["source_replay_val_dir"])
    ood = balanced_pages(config["ood_val_dir"])
    assert not set(source["styles"]) & set(ood["styles"])
    dump({name:{k:v for k,v in data.items() if k!="images"} for name,data in
          [("source",source),("seen",seen),("ood",ood)]}, "sample_manifest.json")
    results = {"seed": SEED, "pages_per_style": PAGES, "job": os.environ["SLURM_JOB_ID"],
               "note": "Balanced validation diagnostic, not full test; model parameters/buffers unchanged. Latent fits are same-image expressivity bounds.",
               "states": {}}
    states = [("initial", RUN_A, None)] + [(f"{arm}_{tag}", run, ckpt)
              for arm,run in [("A",RUN_A),("B",RUN_B)]
              for tag,ckpt in [("best","best_1.pt"),("final","latest.pt")]]
    for tag, run, filename in states:
        if filename:
            checkpoint = torch.load(run/filename, map_location="cpu")
            state = checkpoint["v3_model"]
            assert all(torch.equal(v, initial[k]) for k,v in state.items() if k.startswith("vq."))
            assert all(torch.equal(v,teacher[k]) for k,v in checkpoint["addition_model"].items())
            step = checkpoint["step"]
        else:
            state, step = initial, 0
        v3.model.load_state_dict(state)
        v3.model.eval()
        src, val, new = [encode(v3,d) for d in (source,seen,ood)]
        geo, centers, nearest = geometry(src,val,new,source["styles"],ood["styles"],tag)
        out = {"step":step, "geometry":geo, "source_color":color_report(seen["images"],val["recon"],seen["styles"]),
               "ood_color":color_report(ood["images"],new["recon"],ood["styles"]), "probes":{}}
        # Re-estimate canonical content from CURRENT balanced source train pages.
        mapping = new["indices"].new_tensor([src["indices"][:,i].mode().values for i in range(16)])
        assert mapping.unique().numel()==16
        canonical = v3.model.vq.codebook.detach().cpu()[mapping]
        oracle = canonical[None].expand(len(ood["images"]),-1,-1)
        old_style = centers[nearest,None].expand_as(new["style"])
        variants = {
            "oracle_content": decode(v3,oracle,new["style"]),
            "nearest_old_style": decode(v3,new["content"],old_style),
            "zero_style": decode(v3,new["content"],torch.zeros_like(new["style"])),
            "shuffled_ood_style": decode(v3,new["content"],new["style"].roll(PAGES,0)),
        }
        for name,value in variants.items():
            out["probes"][name] = color_report(ood["images"],value,ood["styles"])
        # Decoder BN interventions keep encoded content/style exactly fixed.
        restore_bn_buffers(v3.model, initial, "decoder.")
        variants["initial_decoder_bn"] = decode(v3,new["content"],new["style"])
        v3.model.load_state_dict(state)
        bn_batch_mode(v3.model.decoder)
        # Mixed-style batches, 1 page/style, prevent trivial single-style batches.
        order = torch.arange(8*PAGES).reshape(8,PAGES).T.flatten()
        mixed = decode(v3,new["content"][order],new["style"][order])
        variants["batch_decoder_bn"] = mixed[order.argsort()]
        v3.model.load_state_dict(state); v3.model.eval()
        for name in ("initial_decoder_bn","batch_decoder_bn"):
            out["probes"][name] = color_report(ood["images"],variants[name],ood["styles"])
        # Decoder encoder-BN mismatch probe: re-encode with initial running stats.
        restore_bn_buffers(v3.model,initial,"encoder.")
        enc_initial_bn = encode(v3,ood)
        out["probes"]["initial_encoder_bn"] = color_report(ood["images"],enc_initial_bn["recon"],ood["styles"])
        v3.model.load_state_dict(state); v3.model.eval()
        # Optimize only eight temporary style vectors, using ordinary image MSE.
        ix = torch.arange(8)*PAGES
        fit, fit_info = latent_fit(v3,ood["images"][ix],new["content"][ix],new["style"][ix])
        out["latent_fit"] = {**fit_info, "before":color_report(ood["images"][ix],new["recon"][ix],ood["styles"],1),
                             "after":color_report(ood["images"][ix],fit,ood["styles"],1)}
        image_grid(ood["images"][ix],{
            "Normal":new["recon"][ix], "Nearest old z_s":variants["nearest_old_style"][ix],
            "Correct content":variants["oracle_content"][ix],
            "Batch decoder BN":variants["batch_decoder_bn"][ix], "Fitted z_s":fit},ood["styles"],tag)
        assert all(torch.equal(v.cpu(),state[k]) for k,v in v3.model.state_dict().items()), "Diagnostic modified model"
        assert all(p.grad is None for p in v3.model.parameters())
        results["states"][tag] = out
        dump(results,"audit.json")
        print(tag,"color",{k:out["ood_color"][k] for k in ("mse","foreground_rgb_mae","foreground_chroma_rmse")},
              "probes",{k:round(v["foreground_chroma_rmse"],4) for k,v in out["probes"].items()},
              "fit",out["latent_fit"]["after"]["foreground_chroma_rmse"],flush=True)
    reference_colors()


if __name__ == "__main__":
    main()
