"""Read-only HexDigits diagnostics, separate from training and selection.

On an allocated GPU, from v5, run
  python -m scripts.ibi_hex_transfer_probes --config <FT.yaml> --output <new.json>
Optionally add --checkpoint <run/latest.pt> to replace source weights with FT
weights. Use the same --split before and after adaptation. Default validation
pages include both parities, unlike the restricted validation selector in FT.
The optional test audit keeps fitting on validation and only replaces scoring
pages. Neither the probes nor the decoder controls set the checkpoint.

Each palette has a separate fit bank. The image reader uses nearest mean RGB
crop over 8 colors x 16 symbols. Report the real and unswapped reconstruction
controls alongside swaps. These are template matches, not ground truth about
ambiguous outputs. Ridge probes and locally re-fit Hungarian measure accessible
information, not whether the same latent dictionary survived adaptation.
"""
from __future__ import annotations

import argparse
import hashlib
import json
import os
from pathlib import Path
from tempfile import TemporaryDirectory
from types import SimpleNamespace

import torch

from src.adapt import _max_state_drift, _state_snapshot, sha256_file
from src.code_metrics import code_semantics
from src.data import STYLE_NAMES, V3PageDataset
from src.finetune_v3 import build_finetune_model, resolve_finetune_config
from src.train import resolve_path, setup_seed
from src.v3_wrapper import load_yaml, prepend_sys_path

SYMBOLS = "0123456789abcdef"
# Each half contains 32 pages per color, ordered [color, repeat, symbol].
N_STYLE, N_REPEAT, N_SYMBOL = 8, 32, 16


def donor_indices(device):
    """Each target uses all 4 opposite-parity colors × 8 opposite-parity symbols.

    Content donor changes color only. Style donor changes symbol only. Both
    donors are exposed for any held-out target in either checkerboard split.
    Both maps permute all scoring crops, with no sampled donor frequency bias.
    """
    idx = torch.arange(N_STYLE * N_REPEAT * N_SYMBOL, device=device)
    s, r, c = idx // (N_REPEAT * N_SYMBOL), idx // N_SYMBOL % N_REPEAT, idx % N_SYMBOL
    other_s = (s + 1 + 2 * (r // 8)) % N_STYLE
    other_c = (c + 1 + 2 * (r % 8)) % N_SYMBOL
    a = (other_s * N_REPEAT + r) * N_SYMBOL + c
    b = (s * N_REPEAT + r) * N_SYMBOL + other_c
    return s, c, a, b


def page_bank(directory, old, fixed_page_split):
    data = V3PageDataset(resolve_path(directory), fragment_len=32, n_fragments=16,
                         deterministic=True, content_symbols=SYMBOLS)
    records = data.page_index.records
    names = sorted({r.style for r in records})
    if len(names) != N_STYLE or (old and names != sorted(STYLE_NAMES)):
        raise ValueError(f"Unexpected color palette: {names}")
    styles = STYLE_NAMES if old else names  # VVI source order, IID OOD parity order
    manifest = SimpleNamespace(s_list=styles, png_paths=[str(r.path) for r in records])
    fit, score, _ = fixed_page_split(manifest, page_count=512, seed=0)
    if set(fit) & set(score) or len(set(fit + score)) != 512:
        raise ValueError("Probe pages must be disjoint")
    return data, styles, fit, score


def load_images(data, ids, styles):
    images, names = [], []
    for j, index in enumerate(ids):
        page = data[index]
        if page["style_name"] != styles[j // N_REPEAT]:
            raise ValueError("Unexpected probe page ordering")
        images.append(page["images"][page["content_labels"].argsort()])
        names.append(Path(page["page_path"]).name)
    return torch.cat(images), names


def image_scores(images, templates, s, c, *, swapped=False):
    """Compare a decoded image to all 128 templates, without known color/label."""
    x, bank = images.flatten(1), templates.flatten(1)
    if not torch.isfinite(x).all() or not torch.isfinite(bank).all():
        raise ValueError("Non-finite probe image")
    pred = (bank.square().sum(1) - 2 * (x @ bank.T)).argmin(1)
    target = s * N_SYMBOL + c
    content_ok, style_ok = pred % N_SYMBOL == c, pred // N_SYMBOL == s
    metrics = {
        "content_accuracy": content_ok, "color_accuracy": style_ok,
        "joint_accuracy": pred == target,
        "target_template_mse": (x - bank[target]).square().mean(1),
    }
    if swapped:
        _, _, a, b = donor_indices(s.device)
        metrics.update(content_follows_style_donor=pred % N_SYMBOL == c[b],
                       color_follows_content_donor=pred // N_SYMBOL == s[a])
    out = {}
    for group, mask in (("all", torch.ones_like(s, dtype=torch.bool)),
                        ("even", (s + c) % 2 == 0), ("odd", (s + c) % 2 == 1)):
        out[group] = {"count": int(mask.sum()), **{
            k: float(v[mask].double().mean()) for k, v in metrics.items()}}
    return out


@torch.inference_mode()
def probe(model, cfg, split, old):
    with prepend_sys_path(resolve_path(cfg["v3_root"])):
        from utils.disentanglement_monitor import fixed_page_split, linear_readouts, code_style_probe

    val_path = cfg["source_replay_val_dir" if old else "ood_val_dir"]
    data, styles, fit_ids, score_ids = page_bank(val_path, old, fixed_page_split)
    fit, fit_names = load_images(data, fit_ids, styles)
    score_path = val_path
    if split == "test":
        score_path = cfg["seen_test_dir" if old else "ood_test_dir"]
        data, test_styles, _, score_ids = page_bank(score_path, old, fixed_page_split)
        if test_styles != styles:
            raise ValueError("Validation/test palette mismatch")
    score, score_names = load_images(data, score_ids, styles)
    if set(fit_names) & set(score_names):
        raise ValueError("Fit and scoring pages overlap")

    dev = model.device
    s, c, a, b = donor_indices(dev)
    templates = fit.reshape(N_STYLE, N_REPEAT, N_SYMBOL, -1).mean(1).flatten(0, 1).to(dev)

    def encode(images):
        batches = [model.encode_and_quantize(x[:, None], freeze_codebook=True)[:4]
                   for x in images.split(256)]
        ec, zs, vq, code = (torch.cat(column) for column in zip(*batches))
        return ec.flatten(1), zs.flatten(1), vq, code.long().flatten()

    ec_fit, zs_fit, _, q_fit = encode(fit)
    ec, zs, vq, q = encode(score)
    targets = {"content": (c, c, N_SYMBOL), "color": (s, s, N_STYLE)}
    probes = {
        "raw_content_branch": linear_readouts(ec_fit, ec, targets),
        "raw_style_branch": linear_readouts(zs_fit, zs, targets),
        "discrete_content_branch": code_style_probe(q_fit, s, q, s, N_SYMBOL, N_STYLE),
    }
    counts = torch.bincount(q * N_SYMBOL + c, minlength=N_SYMBOL ** 2).reshape(N_SYMBOL, N_SYMBOL)
    codes = {**code_semantics(counts.cpu().numpy()), "counts_code_by_symbol": counts.tolist(),
             "active": int((counts.sum(1) > 0).sum())}
    controls = {"real": image_scores(score.to(dev), templates, s, c)}
    index = torch.arange(len(s), device=dev)
    for name, i, j in (("self", index, index), ("swap", a, b)):
        images = torch.cat([model.decode_for_vis(vq[u], zs[v, None])
                            for u, v in zip(i.split(256), j.split(256))])
        controls[name] = image_scores(images, templates, s, c, swapped=(name == "swap"))

    def record(path, names):
        return {"directory": str(resolve_path(path)), "pages": names,
                "names_sha256": hashlib.sha256("\n".join(names).encode()).hexdigest()}

    return {"colors": styles, "fit": record(val_path, fit_names), "score": record(score_path, score_names),
            "codes": codes, "readout": probes, "template_match": controls}


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--config", type=Path, required=True)
    p.add_argument("--checkpoint", type=Path, help="Optional post-adaptation V5 checkpoint")
    p.add_argument("--split", choices=("val", "test"), default="val")
    p.add_argument("--output", type=Path, required=True)
    args = p.parse_args()
    if not os.environ.get("SLURM_JOB_ID") or not torch.cuda.is_available():
        p.error("Use an allocated Slurm CUDA step")
    if args.output.exists():
        raise FileExistsError(args.output)
    setup_seed(0)
    cfg = resolve_finetune_config(load_yaml(args.config))
    if (cfg["content_symbols"] != SYMBOLS or cfg["decoder_style_mode"] != "fragment"
            or cfg["finetune_input_mode"] != "iid_image"):
        raise ValueError("Expected fragment-level HexDigits IID fine-tuning")
    with TemporaryDirectory() as scratch:
        model, _ = build_finetune_model(cfg, Path(scratch), torch.device("cuda"))
    source_hash = cfg["resolved_v3_checkpoint_sha256"]
    path, step = Path(cfg["resolved_v3_checkpoint"]), 0
    if args.checkpoint:
        path = args.checkpoint
        state = torch.load(path, map_location="cpu")
        origin = state["config"]
        if (origin["resolved_v3_checkpoint_sha256"] != source_hash
                or origin["run_name"] != cfg["run_name"]
                or origin["finetune_cell_split"] != cfg["finetune_cell_split"]):
            raise ValueError("Mismatched fine-tuning checkpoint and configuration")
        model.model.load_state_dict(state["v3_model"], strict=True)
        step = int(state["step"])
        del state
    model.set_trainable(False)
    snapshot = _state_snapshot(model.model)
    result = {
        "job": os.environ["SLURM_JOB_ID"], "config": str(args.config.resolve()),
        "config_sha256": sha256_file(args.config), "script_sha256": sha256_file(__file__),
        "checkpoint": str(path.resolve()), "checkpoint_sha256": sha256_file(path),
        "source_sha256": source_hash, "step": step, "score_split": args.split,
        "symbols": SYMBOLS, "split_at_ft": cfg["finetune_cell_split"] if step else None,
        "protocol": "diagnostic_only; 256 fit + 256 score pages per palette; seed 0; "
                    "ridge .01, PCA64; nearest RGB cell mean in [-1,1]; odd offsets on "
                    "both factors, opposite parity donors; Hungarian refit on score only",
    }
    for key in ("source", "ood"):
        results = probe(model, cfg, args.split, old=(key == "source"))
        result[key] = results
        print(key, "Hungarian", results["codes"]["oracle_one_to_one_accuracy"],
              "template matching", {k: v["all"] for k, v in results["template_match"].items()},
              flush=True)
    if _max_state_drift(model.model, snapshot) != 0:
        raise RuntimeError("Model changed during read-only diagnostics")
    result["model_max_abs_drift"] = 0
    payload = json.dumps(result, ensure_ascii=False, indent=2, allow_nan=False)
    args.output.parent.mkdir(parents=True, exist_ok=True)
    with args.output.open("x") as handle:
        handle.write(payload + "\n")
    print("Saved", args.output, flush=True)


if __name__ == "__main__":
    main()
