"""Read-only, balanced 22-class diagnostics for new-content continuation."""
import csv

import numpy as np
import torch
from scipy.optimize import linear_sum_assignment

from .code_metrics import code_semantics
from .pipelines.common import forward_v3_page
from .pipelines.content_expansion import OLD_SYMBOLS, NEW_SYMBOLS, SYMBOLS, LOSS_KEYS
from .v3_wrapper import save_json


def maps_from_counts(counts):
    counts = np.asarray(counts)
    # Counts are label x code; labels must have equal calibration support.
    if np.any(counts.sum(1) == 0) or len(set(counts.sum(1))) != 1:
        raise ValueError("Mapping calibration must be balanced across ALL labels")
    label_to_code = counts.argmax(1)
    code_to_label = np.where(counts.sum(0) > 0, counts.argmax(0), -1)
    semantics = code_semantics(counts.T)
    hungarian = None
    if not semantics["overcomplete"]:
        labels, codes = linear_sum_assignment(-counts)
        hungarian = np.full(counts.shape[1], -1, dtype=int)
        hungarian[codes] = labels
        hungarian = hungarian.tolist()
    healthy = code_to_label[label_to_code] == np.arange(len(counts))
    return {"counts": counts.tolist(), "label_to_code": label_to_code.tolist(),
            "code_to_label": code_to_label.tolist(), "hungarian": hungarian,
            **({"metric_policy": semantics["metric_policy"], "overcomplete": True} if semantics["overcomplete"] else {}),
            "mlccr_old": float(healthy[:16].mean()), "mlccr_new": float(healthy[16:].mean()),
            "mlccr_all": float(healthy.mean())}


@torch.no_grad()
def collect(v3, loss_fn, loader, offset):
    v3.eval()
    n_codes = len(v3.model.vq.codebook)
    counts = np.zeros((22, n_codes), dtype=np.int64)
    by_style, paths, assignments = {}, [], []
    losses = dict.fromkeys(LOSS_KEYS, 0.0)
    pages = 0
    for batch in loader:
        images = batch["images"].to(v3.device)
        out = forward_v3_page(v3, images, loss_fn, freeze_codebook=True)
        labels = batch["content_labels"].numpy() + offset
        codes = out.target_indices.cpu().numpy()
        for y, k, style in zip(labels, codes, batch["style_name"]):
            block = by_style.setdefault(style, np.zeros_like(counts))
            np.add.at(counts, (y, k), 1)
            np.add.at(block, (y, k), 1)
        for key in LOSS_KEYS:
            losses[key] += float(out.losses[key]) * len(images)
        pages += len(images)
        paths.extend(batch["page_path"])
        assignments.extend(codes.tolist())
    if not pages:
        raise ValueError("Empty evaluation loader")
    return {"counts": counts.tolist(), "per_style_counts": {k: v.tolist() for k, v in by_style.items()},
            "losses": {k: v / pages for k, v in losses.items()},
            "page_paths": paths, "assignments": assignments}


def score(observed, mapping, fixed_old=None):
    counts = np.asarray(observed["counts"])
    total = int(counts.sum())
    confusion = np.zeros((22, 23), dtype=np.int64)
    for code, label in enumerate(mapping["code_to_label"]):
        confusion[:, label if label >= 0 else 22] += counts[:, code]
    matched = sum(counts[label, code] for code, label in enumerate(mapping["code_to_label"]) if label >= 0)
    semantics = code_semantics(counts.T)
    assigned = None if semantics["overcomplete"] else sum(
        counts[label, code] for code, label in enumerate(mapping["hungarian"]) if label >= 0) / total
    usage = counts.sum(0) / total
    nonzero = usage > 0
    result = {
        "accuracy": float(matched / total), "majority_recognition": float(matched / total),
        "hungarian_accuracy": None if assigned is None else float(assigned),
        "oracle_one_to_one": semantics["oracle_one_to_one_accuracy"],
        "active_codes": int(nonzero.sum()),
        "usage_perplexity": float(np.exp(-(usage[nonzero] * np.log(usage[nonzero])).sum())),
        "new_atom_fraction": float(counts[:, 16:].sum() / total),
        "code_purity": float(counts.max(0).sum() / total),
        "label_purity": float(counts.max(1).sum() / total),
        "count": total, "confusion": confusion.tolist(), "code_counts": counts.sum(0).tolist(),
        "per_style_accuracy": {},
    }
    for style, data in observed["per_style_counts"].items():
        data = np.asarray(data)
        correct = sum(data[label, code] for code, label in enumerate(mapping["code_to_label"]) if label >= 0)
        result["per_style_accuracy"][style] = float(correct / data.sum())
    if fixed_old is not None:
        result["fixed_old_accuracy"] = float(sum(counts[label, code] for code, label in enumerate(fixed_old)
                                                if 0 <= label < 16) / total)
    return result


def joint_health(old, new, calibration_mapping=None):
    counts = np.asarray(old["counts"]) + np.asarray(new["counts"])
    if len(set(counts.sum(1))) != 1:
        raise ValueError("Joint health requires equal samples per old/new label")
    mapping = maps_from_counts(counts)
    semantics = code_semantics(counts.T)
    recognition = None
    if calibration_mapping is not None:
        recognition = float(sum(counts[label, code] for code, label in
                            enumerate(calibration_mapping["code_to_label"]) if label >= 0) / counts.sum())
    used = counts.sum(0) > 0
    p = counts.sum(0) / counts.sum()
    return {"oracle_one_to_one": semantics["oracle_one_to_one_accuracy"],
            "code_purity": semantics["code_purity"], "majority_recognition": recognition,
            "overcomplete": semantics["overcomplete"], "metric_policy": semantics["metric_policy"],
            "mlccr_all": mapping["mlccr_all"], "active_codes": int(used.sum()),
            "unused_code_count": int((~used).sum()),
            "unused_code_indices": np.flatnonzero(~used).tolist(),
            "old_slot_active_codes": int(used[:16].sum()),
            "new_slot_active_codes": int(used[16:].sum()),
            "usage_perplexity": float(np.exp(-(p[used] * np.log(p[used])).sum())),
            "counts": counts.tolist()}


def confusion_for_plot(confusion):
    """The optional unknown-label bin is NOT a 23rd VQ atom."""
    matrix = np.asarray(confusion)
    if matrix.ndim != 2 or matrix.shape[1] != 23:
        raise ValueError("Expected 22 predicted labels plus an unmapped-label bin")
    labels = list(SYMBOLS)
    if matrix[:, -1].sum() == 0:
        matrix = matrix[:, :-1]
    else:
        labels.append("unmapped")
    return matrix, labels


def slot_usage(counts):
    counts = np.asarray(counts)
    if counts.ndim != 2 or counts.shape[0] != len(SYMBOLS) or counts.shape[1] <= 16:
        raise ValueError("Expected 22 true labels x K physical code slots, K > 16")
    old, new = counts[:16].sum(0), counts[16:].sum(0)
    return {"old_content": old.tolist(), "new_content": new.tolist(),
            "total": (old + new).tolist(), "unused_indices": np.flatnonzero(old + new == 0).tolist()}


def plot_curves(run_dir):
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    with (run_dir / "metrics.csv").open() as f:
        rows = list(csv.DictReader(f))
    steps = [int(r["step"]) for r in rows]

    def line(ax, key, label, index):
        values = [float(r[key]) if r.get(key) not in (None, "") else np.nan for r in rows]
        if not np.isfinite(values).any():
            return
        ax.plot(steps, values, label=label, linestyle=("-", "--", ":", "-.")[index % 4])

    overcomplete = any(r.get("overcomplete") in ("True", "true", "1") for r in rows)
    panels = [
        ("New content (A-F)", [("new_accuracy", "Current majority"), ("new_code_purity", "Code purity")] + ([] if overcomplete else [("new_hungarian_accuracy", "Joint-calibration Hungarian"), ("new_oracle_one_to_one", "New-only oracle")])),
        ("Old content retention", [("old_accuracy", "Current majority"), ("old_code_purity", "Code purity"), ("old_fixed_old_accuracy", "Initial mapping")] + ([] if overcomplete else [("old_hungarian_accuracy", "Joint-calibration Hungarian")])),
        ("Joint 22-class health", [("joint_majority_recognition", "Current majority"), ("joint_code_purity", "Code purity"), ("mlccr_all", "Calibration MLCCR22")] + ([] if overcomplete else [("joint_oracle_one_to_one", "Joint oracle")])),
        ("Validation reconstruction", [("new_recon_loss", "New"), ("old_recon_loss", "Old")]),
        ("Observed code use", [("joint_active_codes", "Joint active"), ("joint_usage_perplexity", "Joint perplexity")]),
        ("Mean atom L2 from expanded initialization", [("old_atom_l2", "Original16"), ("new_atom_l2", "Appended atoms")]),
    ]
    fig, axes = plt.subplots(2, 3, figsize=(16, 9))
    for ax, (title, lines) in zip(axes.flat, panels):
        for i, (key, label) in enumerate(lines):
            line(ax, key, label, i)
        ax.set(title=title, xlabel="Step")
        if ax.get_legend_handles_labels()[0]:
            ax.legend(fontsize=8)
        ax.grid(alpha=.2)
    fig.tight_layout()
    fig.savefig(run_dir / "vis/content_curves.png", dpi=150)
    plt.close(fig)
    panels = [
        ("New raw reconstruction / commitment", [(f"optim_new_{k}_loss", k) for k in ("recon", "commit")]),
        ("Old replay raw reconstruction / commitment", [(f"optim_old_{k}_loss", k) for k in ("recon", "commit")]),
        ("New raw V3 loss (including zero terms)", [(f"optim_new_{k}_loss", k) for k in ("content", "style", "sample", "fragment", "v3")]),
        ("Old replay raw V3 loss", [(f"optim_old_{k}_loss", k) for k in ("content", "style", "sample", "fragment", "v3")]),
        ("Weighted optimizer components", [("optim_new_total_loss", "New objective"), ("optim_weighted_old_loss", "Replay objective")]),
        ("Optimizer total / label-free selector", [("optim_loss", "Optimizer total"), ("val_objective", "New validation recon")]),
    ]
    fig, axes = plt.subplots(2, 3, figsize=(16, 9))
    for ax, (title, lines) in zip(axes.flat, panels):
        for i, (key, label) in enumerate(lines):
            line(ax, key, label, i)
        ax.set(title=title, xlabel="Step")
        if ax.get_legend_handles_labels()[0]:
            ax.legend(fontsize=8)
        ax.grid(alpha=.2)
    fig.tight_layout()
    fig.savefig(run_dir / "vis/loss_curves.png", dpi=150)
    plt.close(fig)


@torch.no_grad()
def visuals(v3, loaders, payload, run_dir, tag):
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    v3.eval()
    mapping = payload["mapping"]["code_to_label"]
    reconstruction_data = {}
    for domain, symbols, offset in (("old", OLD_SYMBOLS, 0), ("new", NEW_SYMBOLS, 16)):
        matrix, prediction_labels = confusion_for_plot(payload[domain]["confusion"])
        matrix = matrix[offset:offset + len(symbols)]
        matrix = matrix / matrix.sum(1, keepdims=True)
        fig, ax = plt.subplots(figsize=(14, max(4, len(symbols) * .42)))
        im = ax.imshow(matrix, vmin=0, vmax=1, cmap="Blues", aspect="auto")
        ax.set_xticks(range(len(prediction_labels)), prediction_labels)
        ax.set_yticks(range(len(symbols)), list(symbols))
        for i, j in zip(*np.nonzero(matrix)):
            ax.text(j, i, f"{matrix[i, j]:.2f}", ha="center", va="center", fontsize=9,
                    color="white" if matrix[i, j] > .55 else "black")
        ax.set(title=f"{domain} content | {tag} | current-map match={payload[domain]['accuracy']:.4f}", xlabel="Predicted symbol (not code ID)")
        fig.colorbar(im, ax=ax)
        fig.tight_layout()
        fig.savefig(run_dir / "vis" / f"{domain}_confusion_{tag}.png", dpi=160)
        plt.close(fig)
        samples = {}
        for batch in loaders[domain]:
            for i, style in enumerate(batch["style_name"]):
                if style not in samples:
                    samples[style] = (batch["images"][i], batch["content_labels"][i], batch["page_path"][i])
            if len(samples) == 8:
                break
        styles = sorted(samples)
        images = torch.stack([samples[s][0] for s in styles]).to(v3.device)
        recon, _, _, codes, _, _ = v3.model(images, freeze_codebook=True)
        reconstruction_data[domain] = (samples, styles, images, recon, codes)
        fig, axes = plt.subplots(len(symbols), 16, figsize=(20, 1.3 * len(symbols)), squeeze=False)
        manifest = []
        for col, style in enumerate(styles):
            labels = samples[style][1]
            for label in range(len(symbols)):
                pos = int((labels == label).nonzero()[0])
                code = int(codes[col, pos])
                prediction = mapping[code]
                name = SYMBOLS[prediction] if prediction >= 0 else "?"
                for side, source in enumerate((images, recon)):
                    ax = axes[label, 2 * col + side]
                    ax.imshow(((source[col, pos].cpu().permute(1, 2, 0) + 1) / 2).clamp(0, 1))
                    ax.set_xticks([])
                    ax.set_yticks([])
                    if label == 0:
                        ax.set_title(f"{style}\n{'original' if side == 0 else 'recon'}", fontsize=9)
                    if side == 1:
                        ax.set_xlabel(f"q{code}:{name}", fontsize=9)
                    if col == side == 0:
                        ax.set_ylabel(symbols[label], rotation=0, fontsize=13, labelpad=10)
                manifest.append(dict(path=samples[style][2], position=pos, symbol=symbols[label],
                                     code=code, predicted_symbol=name))
        fig.suptitle(f"{domain} content reconstruction | {tag} | current calibration labels")
        fig.tight_layout(rect=(0, 0, 1, .98))
        fig.savefig(run_dir / "vis" / f"{domain}_reconstruction_{tag}.png", dpi=130)
        plt.close(fig)
        save_json(manifest, run_dir / "vis" / f"{domain}_samples_{tag}.json")

    counts = np.asarray(payload["joint"]["counts"])
    n_codes = counts.shape[1]
    usage = slot_usage(counts)
    matrix = counts / counts.sum(1, keepdims=True)
    fig, ax = plt.subplots(figsize=(max(13, n_codes * .5), 11))
    im = ax.imshow(matrix, vmin=0, vmax=1, cmap="Blues")
    ax.set_xticks(range(n_codes), [f"q{k}" for k in range(n_codes)], rotation=90)
    ax.set_yticks(range(22), list(SYMBOLS))
    ax.axhline(15.5, color="#647970", linewidth=1.5)
    ax.axvline(15.5, color="#647970", linewidth=1.5)
    for i, j in zip(*np.nonzero(matrix)):
        ax.text(j, i, f"{matrix[i,j]:.2f}", ha="center", va="center", fontsize=8,
                color="white" if matrix[i,j] > .55 else "black")
    semantic_text = f"code purity={code_semantics(counts.T)['code_purity']:.4f}"
    if payload["joint"].get("majority_recognition") is not None:
        semantic_text += f" | majority recognition={payload['joint']['majority_recognition']:.4f}"
    if n_codes <= len(SYMBOLS) and payload["joint"].get("oracle_one_to_one") is not None:
        semantic_text += f" | oracle={payload['joint']['oracle_one_to_one']:.4f}"
    ax.set(title=f"All 22 contents vs all {n_codes} physical codes | {tag}\n"
                 f"active={n_codes-len(usage['unused_indices'])}/{n_codes} | {semantic_text}",
           xlabel=f"Physical code ID (q0-15 original slots; q16-{n_codes-1} appended slots)", ylabel="True glyph")
    fig.colorbar(im, ax=ax)
    fig.tight_layout()
    fig.savefig(run_dir / "vis" / f"joint_code_match_{tag}.png", dpi=160)
    plt.close(fig)
    fig, ax = plt.subplots(figsize=(13, 4.5))
    ax.bar(range(n_codes), usage["old_content"], color="#687e91", label="Old-content images")
    ax.bar(range(n_codes), usage["new_content"], bottom=usage["old_content"], color="#88a38c", label="New-content images")
    for i, n in enumerate(usage["total"]):
        ax.text(i, n, str(n), ha="center", va="bottom", fontsize=9)
    ax.set_xticks(range(n_codes), [f"q{k}" for k in range(n_codes)], rotation=90)
    ax.axvline(15.5, color="#555555", linestyle="--")
    ax.set(title=f"Observed code usage on joint validation | {tag} | unused={usage['unused_indices']}",
           ylabel="Image assignments (balanced per true label)")
    ax.margins(y=.15)
    ax.legend()
    fig.tight_layout()
    fig.savefig(run_dir / "vis" / f"joint_code_usage_{tag}.png", dpi=160)
    plt.close(fig)

    fig, axes = plt.subplots(22, 16, figsize=(20, 28.6), squeeze=False)
    manifest = []
    for domain, symbols, offset in (("old", OLD_SYMBOLS, 0), ("new", NEW_SYMBOLS, 16)):
        samples, styles, images, recon, codes = reconstruction_data[domain]
        for col, style in enumerate(styles):
            for label in range(len(symbols)):
                row = offset + label
                pos = int((samples[style][1] == label).nonzero()[0])
                code = int(codes[col, pos])
                assigned = mapping[code]
                name = SYMBOLS[assigned] if assigned >= 0 else "unmapped"
                for side, source in enumerate((images, recon)):
                    ax = axes[row, 2 * col + side]
                    ax.imshow(((source[col, pos].cpu().permute(1, 2, 0) + 1) / 2).clamp(0, 1))
                    ax.set_xticks([])
                    ax.set_yticks([])
                    if row == 0:
                        ax.set_title(f"{style}\n{'original' if side == 0 else 'recon'}", fontsize=9)
                    if side == 1:
                        ax.set_xlabel(f"q{code}:{name}", fontsize=9)
                    if col == side == 0:
                        ax.set_ylabel(SYMBOLS[row], rotation=0, fontsize=13, labelpad=10)
                manifest.append(dict(domain=domain, path=samples[style][2], position=pos,
                                     symbol=SYMBOLS[row], code=code, predicted_symbol=name))
    fig.suptitle(f"ALL old + new content, regardless of replay | {tag} | observed-image reconstruction")
    fig.tight_layout(rect=(0, 0, 1, .985))
    fig.savefig(run_dir / "vis" / f"joint_reconstruction_{tag}.png", dpi=130)
    plt.close(fig)
    save_json({"usage": usage, "samples": manifest}, run_dir / "vis" / f"joint_visuals_{tag}.json")

    # Decode every physical slot, even if no evaluation image selected it.
    samples, styles, images, _, _ = reconstruction_data["old"]
    _, style_vectors = v3.model.encode(images)
    style_vectors = style_vectors.mean(1, keepdim=True).expand(-1, n_codes, -1)
    atoms = v3.model.lift_vq_codes(v3.model.vq.codebook).unsqueeze(0).expand(8, -1, -1)
    decoded = v3.model.decode(atoms, style_vectors)
    fig, axes = plt.subplots(n_codes, 8, figsize=(11, n_codes * 1.15), squeeze=False)
    for code in range(n_codes):
        name = SYMBOLS[mapping[code]] if mapping[code] >= 0 else "unmapped"
        for col, style in enumerate(styles):
            ax = axes[code, col]
            ax.imshow(((decoded[col, code].cpu().permute(1, 2, 0) + 1) / 2).clamp(0, 1))
            ax.set_xticks([])
            ax.set_yticks([])
            if code == 0:
                ax.set_title(style, fontsize=10)
            if col == 0:
                ax.set_ylabel(f"q{code}: {name}\n{'old slot' if code < 16 else 'new slot'}", rotation=0,
                              ha="right", fontsize=9, labelpad=10)
    fig.suptitle(f"Decode all {n_codes} code slots | {tag}\nStyle held to mean of fixed old-validation page per color")
    fig.tight_layout(rect=(0, 0, 1, .98))
    fig.savefig(run_dir / "vis" / f"codebook_reconstruction_{tag}.png", dpi=130)
    plt.close(fig)
    save_json({"style_page_paths": {s: samples[s][2] for s in styles},
               "style_source": "mean raw style over each fixed old-validation page",
               "current_code_to_label": mapping, "counts": usage["total"]},
              run_dir / "vis" / f"codebook_reconstruction_{tag}.json")
