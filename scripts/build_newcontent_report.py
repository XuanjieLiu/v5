"""Build a portable evidence report from saved content-expansion results.

No model inference or training. Run inside a SLURM allocation.
"""
import csv
import html
import json
import os
import shutil
from pathlib import Path
from string import Template

import build_oct25_report as report
import matplotlib.pyplot as plt
import numpy as np
from PIL import Image
import yaml


ROOT = report.ROOT
OUT = ROOT / "reports/2026-11-02-new-content-finetuning-and-codebook-capacity"
ASSETS = OUT / "assets"
DATA = OUT / "data"
SYMBOLS = "0123456789abcdefABCDEF"
RUNS = [
    ("N01", 1, "K22 / V3 loss off / separate 10k", "20261031-1525__hex_rank2_newcontent_k22_replay1_v3loss0_s0_10k"),
    ("N02", 1, "K22 / V3 loss on / separate 10k", "20261031-1525__hex_rank2_newcontent_k22_replay1_v3loss1_s0_10k"),
    ("N03", 1, "K22 / V3 loss off / mixed continuation 40k", "20261101-1224__hex_rank2_newcontent_k22_mixed_replay1_v3loss0_s0_cont40k"),
    ("N04", 1, "K22 / V3 loss on / mixed continuation 40k", "20261101-1224__hex_rank2_newcontent_k22_mixed_replay1_v3loss1_s0_cont40k"),
    ("N05", 2, "K32 / old styles / V3 loss off", "20261101-1634__hex_rank2_newcontent_k32_mixed_replay1_v3loss0_s0_10k"),
    ("N06", 2, "K32 / old styles / V3 loss on", "20261101-1634__hex_rank2_newcontent_k32_mixed_replay1_v3loss1_s0_10k"),
    ("N07", 3, "K32 / new styles / V3 loss off", "20261101-2151__hex_rank2_allcontent_ood_k32_mixed_replay1_v3loss0_s0_10k"),
    ("N08", 3, "K32 / new styles / V3 loss on", "20261101-2151__hex_rank2_allcontent_ood_k32_mixed_replay1_v3loss1_s0_10k"),
    ("N09", 4, "K32 / old styles / new content only / V3 loss off", "20261101-1838__hex_rank2_newcontent_k32_replay0_v3loss0_s0_10k"),
    ("N10", 4, "K32 / old styles / new content only / V3 loss on", "20261101-1838__hex_rank2_newcontent_k32_replay0_v3loss1_s0_10k"),
]
GROUPS = {1: ["N01", "N02", "N03", "N04"], 2: ["N05", "N06"],
          3: ["N07", "N08"], 4: ["N09", "N10"]}


def button(record, state, metric, highlight=""):
    domain = {"new": "new", "old": "old", "purity": "joint"}[metric]
    value = report.percent(record[state][metric])
    return (f'<button class="metric {highlight}" data-run="{record["id"]}" '
            f'data-state="{state}" data-domain="{domain}" type="button" '
            f'aria-label="{record["id"]} {state} {metric} {value}: checkpoint figures">{value}</button>')


def result_table(records, keys):
    r = records[keys[0]]
    rows = [["Before fine-tuning / expanded VQ", button(r, "baseline", "new"),
             button(r, "baseline", "old"), "0", "&mdash;", "&mdash;"]]
    for key in keys:
        r = records[key]
        label = r["label"].replace("K32 / old styles / ", "").replace("K32 / new styles / ", "")
        rows.append([report.reference(key) + " " + label, button(r, "best", "new"),
                     button(r, "best", "old"), f'{r["best"]["step"]:,}',
                     button(r, "final", "new"), button(r, "final", "old")])
    return report.table(["Experiment", "Best new", "Best old", "Best step", "Final new", "Final old"],
                        rows, ["baseline-row"] + [""] * len(keys), table_class="result-table")


def health_table(records, keys):
    rows = []
    for key in keys:
        r = records[key]
        rows.append([report.reference(key), button(r, "best", "purity"), button(r, "final", "purity"),
                     f'{r["final"]["active_codes"]} / {r["k"]}', f'{r["final"]["perplexity"]:.2f}',
                     f'{r["final"]["new_recon"]:.5f}', f'{r["final"]["old_recon"]:.5f}'])
    return report.table(["Run", "Best joint purity", "Final joint purity", "Active codes", "Perplexity",
                         "New recon MSE", "Old recon MSE"], rows)


def switches(records, keys):
    rows = []
    for key in keys:
        r = records[key]
        rows.append([report.reference(key), "1", "0.1", str(r["v3_weight"]),
                     "1" if r["replay"] else "Off", f'All {r["k"]} / image EMA'])
    return ('<div class="loss-toolbar"><h3>Objective and update switches</h3>'
            '<button class="model-trigger" type="button" aria-haspopup="dialog">Model &amp; losses</button></div>' +
            report.table(["Run", "L1 / Recon", "L2 / Commit", "L3 / V3 loss", "Old replay", "Codebook"],
                         rows, numeric={1, 2, 3, 4}))


def get_records():
    records, provenance = {}, {"date": "2026-11-02", "slurm_job_id": os.environ["SLURM_JOB_ID"],
                               "runs": [], "figures": [], "data_examples": []}
    for key, group, label, name in RUNS:
        base = ROOT / "runs" / name
        cfg = yaml.safe_load((base / "config.yaml").read_text())
        summary = report.read_json(base / "adaptation_summary.json")
        metrics = [json.loads(line) for line in (base / "metrics.jsonl").read_text().splitlines()]
        assert summary["final"]["step"] in (10000, 40000)
        assert cfg["seed"] == 0
        r = dict(id=key, group=group, label=label, name=name, config=cfg,
                 k=cfg.get("content_codebook_size", 22), replay=cfg["source_replay_enabled"],
                 v3_weight=cfg["finetune_structure_loss_weight"],
                 forward=cfg.get("content_forward_mode", "separate"),
                 palette="new" if group == 3 else "old")
        for state in ("baseline", "best", "final"):
            p = summary[state]
            counts = np.asarray(p["joint_test"]["counts"], dtype=np.int64)
            mapping = np.asarray(p["mapping"]["code_to_label"], dtype=np.int64)
            assert counts.shape == (22, r["k"])
            assert np.all(counts.sum(1) == 2048), "Full joint test is not label-balanced"
            assert np.all(np.asarray(p["mapping"]["counts"]).sum(1) == 128)
            purity = float(counts.max(0).sum() / counts.sum())
            majority = float(sum(counts[y, k] for k, y in enumerate(mapping) if y >= 0) / counts.sum())
            for domain, offset, nlabels, n in (("new", 16, 6, 12288), ("old", 0, 16, 32768)):
                assert p[f"{domain}_test"]["count"] == n
                actual = sum(counts[y, k] for k, y in enumerate(mapping) if offset <= y < offset + nlabels) / n
                assert np.isclose(actual, p[f"{domain}_test"]["accuracy"]), "Recognition/mapping mismatch"
            if "code_purity" in p["joint_test"]:
                assert np.isclose(purity, p["joint_test"]["code_purity"])
            r[state] = dict(step=p.get("step", 0), new=p["new_test"]["accuracy"], old=p["old_test"]["accuracy"],
                            purity=purity, joint_majority=majority, active_codes=int((counts.sum(0) > 0).sum()),
                            perplexity=p["joint_test"]["usage_perplexity"],
                            new_recon=p["new"]["losses"]["recon_loss"], old_recon=p["old"]["losses"]["recon_loss"],
                            counts=counts.tolist(), code_to_label=mapping.tolist(),
                            new_test_pages=p["new_test"]["page_paths"], old_test_pages=p["old_test"]["page_paths"])
        assert r["best"]["step"] == summary["best_step"]
        selected = min((m for m in metrics if m["step"] > 0), key=lambda m: m["val_objective"])
        assert selected["step"] == summary["best_step"]
        r["trajectory"] = [{k: m.get(k) for k in ("step", "val_objective", "new_accuracy", "old_accuracy",
                              "joint_code_purity", "ema_replacements_since_start")} for m in metrics]
        r["initial_sha256"] = cfg.get("expanded_checkpoint_sha256")
        records[key] = r
        report.save_json(DATA / "runs" / f"{key}.json", r)
        shutil.copy2(base / "config.yaml", DATA / "runs" / f"{key}.yaml")
        provenance["runs"].append(dict(id=key, path=str(base.relative_to(ROOT)),
             hashes={name: report.digest(base / name) for name in ("config.yaml", "adaptation_summary.json", "metrics.jsonl")}))
    for keys in GROUPS.values():
        first = records[keys[0]]
        for key in keys:
            for domain in ("new", "old"):
                for state in ("baseline", "best", "final"):
                    assert records[key][state][f"{domain}_test_pages"] == first["baseline"][f"{domain}_test_pages"]
    assert records["N05"]["initial_sha256"] == records["N06"]["initial_sha256"]
    assert records["N07"]["initial_sha256"] == records["N08"]["initial_sha256"]
    return records, provenance


def galleries(records, provenance):
    (ASSETS / "checkpoints").mkdir(exist_ok=True)
    output = {}
    for key, r in records.items():
        output[key] = {}
        for state in ("baseline", "best", "final"):
            step = r[state]["step"]
            tag = "baseline" if state == "baseline" else f"{state}_step_{step:08d}"
            payload = dict(title=f"{key} / {state} / step {step:,}", run=r["name"],
                context=(f'Full test: new {report.percent(r[state]["new"])} (12,288 images), '
                         f'old {report.percent(r[state]["old"])} (32,768 images), '
                         f'joint code purity {report.percent(r[state]["purity"])}. '
                         'Figures use held-out validation pages. Old/new refer to CONTENT, not color.'), plots=[])
            for pid, filename, label, description in (
                ("new-match", "new_confusion", "New code match", "A-F recognition using this checkpoint's joint 22-label calibration mapping."),
                ("old-match", "old_confusion", "Old code match", "0-9/a-f recognition using the same joint calibration mapping."),
                ("joint-match", "joint_code_match", "22-class code usage", "True glyph versus physical code ID; all 22 classes and all code slots are shown, not a one-to-one remapping."),
                ("new-recon", "new_reconstruction", "New reconstruction", "Observed-image content and per-image style are decoded; no arithmetic path."),
                ("old-recon", "old_reconstruction", "Old reconstruction", "Held-out old-content pages are evaluated even in runs without old-content replay."),
                ("atoms", "codebook_reconstruction", "All code slots", "Direct codebook decoding; labels are checkpoint-specific calibration diagnostics."),
            ):
                src = ROOT / "runs" / r["name"] / "vis" / f"{filename}_{tag}.png"
                sha = report.digest(src)
                dst = ASSETS / "checkpoints" / f"{sha[:24]}.png"
                if not dst.exists():
                    shutil.copy2(src, dst)
                relative = str(dst.relative_to(OUT))
                payload["plots"].append(dict(id=pid, label=label, src=relative, description=description))
                provenance["figures"].append(dict(source=str(src.relative_to(ROOT)), destination=relative, sha256=sha))
            output[key][state] = payload
    framework = dict(title="New-content fine-tuning framework", context="One shared model. No arithmetic in these experiments.", plots=[
        dict(id="model", label="Framework", src="assets/model_full_finetuning.svg", description="Mixed image forward for fresh K32 runs; historical K22 exceptions are marked."),
        dict(id="losses", label="Loss formulas", src="assets/loss_dictionary.svg", description="V3 entire loss combines reconstruction, commitment and optional four-term V3 loss.")])
    report.save_json(DATA / "visualizations.json", output)
    (ASSETS / "visualizations.js").write_text("window.REPORT_VISUALS = " + json.dumps(output) + ";\nwindow.REPORT_FRAMEWORK = " + json.dumps(framework) + ";\n")
    return output


def diagrams():
    d = report.Diagram(1400, 760, "Content expansion: shared image fine-tuning with optional V3 loss")
    d.text(700, 36, "NEW-CONTENT FINE-TUNING / ONE SHARED MODEL", 25, weight="600")
    d.box(35, 75, 360, 85, ["Original K16 / epoch 59", "Preserve the pretrained 16-atom prefix"], frozen=True)
    d.box(505, 75, 365, 85, ["Append K - 16 atoms", "Unlabeled new-train feature KMeans"])
    d.box(1000, 75, 350, 85, ["Expanded K22 or K32", "All atoms open to image EMA"])
    d.path([(405, 116), (495, 116)]); d.path([(880, 116), (990, 116)])
    d.text(700, 202, "No character labels in initialization or optimization; no arithmetic operator", 18)
    d.box(35, 250, 245, 90, ["New A-F pages", "64 pages x 6 = 384 images"], data=True)
    d.box(35, 385, 245, 90, ["Old 0-9 / a-f pages", "24 x 16 = 384 / optional"], data=True)
    d.box(385, 302, 250, 115, ["Shared encoder", "content z + style s", "BN updates on mixed images"])
    d.box(745, 302, 220, 115, ["VQ + STE", "e = nearest atom", "Image EMA for all K"])
    d.box(1070, 302, 280, 115, ["Shared decoder", "reconstruct D(e, s)", "Per-image style / trainable"])
    d.path([(290, 290), (330, 290), (330, 355), (375, 355)])
    d.path([(290, 430), (330, 430), (330, 375), (375, 375)])
    d.path([(645, 365), (735, 365)]); d.path([(975, 365), (1060, 365)])
    d.path([(520, 292), (520, 235), (1210, 235), (1210, 292)])
    d.text(865, 226, "s / own-image style", 17)
    d.loss(1070, 480, 280, 85, "L1 / Reconstruction", "MSE against observed images")
    d.loss(735, 480, 240, 85, "L2 / Commitment", "Pull z toward stopgrad(e)")
    d.loss(380, 480, 270, 85, "L3 / V3 loss", "Four terms; weight 0 or 1")
    d.path([(1210, 427), (1210, 470)])
    d.path([(855, 427), (855, 470)])
    d.path([(510, 427), (510, 470)])
    d.path([(1210, 575), (1210, 605), (1370, 605), (1370, 365), (1360, 365)], gradient=True)
    d.path([(855, 575), (855, 595), (680, 595), (680, 395), (645, 395)], gradient=True)
    d.path([(370, 523), (350, 523), (350, 395), (375, 395)], gradient=True)
    d.text(700, 644, "L_total = L_new + replay_weight * L_old    |    L_domain = L1 + 0.1 L2 + lambda L3", 21)
    d.text(700, 684, "Blue: data / objective inputs     Dashed rust: backpropagation     Green: trainable or EMA-updated", 17)
    d.text(700, 724, "Page axes (6 or 16 fragments) are restored for each domain's V3 loss; not a single 22-fragment page.", 17)
    d.save("model_full_finetuning.svg")
    fig, ax = plt.subplots(figsize=(14, 8.6))
    fig.patch.set_facecolor("white"); ax.set_axis_off()
    rows = [
        ("L1", "Reconstruction", r"$\mathrm{MSE}(D(e,s),x)$", "Own observed image; decoder and both encoder heads train."),
        ("L2", "Commitment", r"$\mathrm{MSE}(z,\mathrm{sg}(e))$", "Coefficient 0.1; codebook updates separately through image EMA."),
        ("L3", "V3 loss", r"$L_{\mathrm{content}}+L_{\mathrm{style}}+L_{\mathrm{sample}}+L_{\mathrm{fragment}}$", "Coefficient lambda = 0 or 1, on both new and replay domains."),
        ("", "Four V3 terms", r"$[r-C_f/(C_b+\epsilon)]_+/r\quad [r-S_b/(S_f+\epsilon)]_+/r$", "Content / style; hinge [u]+ = max(u, 0)."),
        ("", "", r"$[r-S_b/(C_b+\epsilon)]_+/r\quad [r-C_f/(S_f+\epsilon)]_+/r$", "Sample / fragment; r = 15, epsilon = 1e-5."),
        ("", "V3 entire loss", r"$L_d=L_1^{(d)}+0.1L_2^{(d)}+\lambda L_3^{(d)}$", "d is new or old content; objectives are reduced within each domain."),
        ("", "Optimizer objective", r"$L_{\mathrm{total}}=L_{\mathrm{new}}+\rho L_{\mathrm{old}}$", "rho = 1 with replay, 0 without replay. No addition or rank loss."),
    ]
    ax.text(.02, .98, "LOSS DICTIONARY", fontsize=21, weight="bold", va="top", transform=ax.transAxes)
    for i, (ident, name, formula, note) in enumerate(rows):
        y = .89 - i * .108
        ax.axhline(y + .026, color="#dce0da", linewidth=.8)
        ax.text(.02, y, ident, color=report.RUST, fontsize=16, weight="bold", transform=ax.transAxes, va="top")
        ax.text(.08, y, name, fontsize=14, weight="bold", transform=ax.transAxes, va="top")
        ax.text(.30, y + .004, formula, fontsize=17, transform=ax.transAxes, va="top")
        ax.text(.30, y - .047, note, fontsize=11, color="#626963", transform=ax.transAxes, va="top")
    ax.text(.02, .085, "x: image; z: raw content; e: VQ atom; s: style; D: decoder; sg: stop-gradient.", fontsize=11, transform=ax.transAxes)
    ax.text(.02, .045, "C_f / C_b: within / between-page spread, averaged over raw and VQ; S_f / S_b: style spread.", fontsize=11, transform=ax.transAxes)
    ax.text(.02, .005, "Spread uses mean pairwise Euclidean distance; between-page spread uses page means.", fontsize=11, transform=ax.transAxes)
    report.finish_plot(fig, "loss_dictionary")


def data_examples(records, provenance):
    for group, key, styles in ((1, "N05", ("blue", "red")), (3, "N07", ("pink", "cyan"))):
        cfg = records[key]["config"]
        for style in styles:
            fig, axes = plt.subplots(3, 8, figsize=(9, 5), squeeze=False)
            for ax in axes.flat:
                ax.axis("off")
            for row, domain in enumerate(("old", "new")):
                root = (ROOT / cfg[f"{domain}_data_root"]).resolve()
                manifest = report.read_json(root / "manifest.json")
                candidates = manifest.get("entries", manifest.get("pages", []))
                item = next(e for e in candidates if e["split"] == "train" and e["style"] == style)
                symbols = item.get("text", item.get("symbols"))
                if isinstance(symbols, list):
                    symbols = "".join(symbols)
                src = root / item["path"]
                with Image.open(src) as im:
                    for pos, symbol in enumerate(symbols):
                        ax = axes[pos // 8, pos % 8] if domain == "old" else axes[2, pos]
                        ax.imshow(im.crop((32 * pos, 0, 32 * (pos + 1), 48)).convert("RGB"))
                        ax.set_title(symbol, fontsize=15, pad=5)
                provenance["data_examples"].append(dict(domain=domain, style=style, source=str(src),
                     sha256=report.digest(src), symbols=symbols, training_only=True))
            axes[2, 6].text(0, .5, "New\nglyphs", fontsize=13, va="center")
            fig.suptitle(f'{style} / old 16 (top two rows) + new 6', fontsize=16)
            fig.subplots_adjust(left=.035, right=.965, bottom=.035, top=.85, wspace=.30, hspace=.65)
            fig.savefig(ASSETS / f"data_{style}.png", dpi=160, facecolor="white")
            plt.close(fig)


def overview(records):
    keys = ["N03", "N04", "N05", "N06", "N07", "N08", "N09", "N10"]
    fig, axes = plt.subplots(1, 3, figsize=(13, 5.8), sharey=True, layout="constrained")
    for ax, (metric, title) in zip(axes, (("new", "New A-F recognition"), ("old", "Old 0-9/a-f recognition"), ("purity", "Joint 22-class code purity"))):
        y = np.arange(len(keys))
        values = [100 * records[k]["final"][metric] for k in keys]
        ax.barh(y, values, color=[report.TEAL if records[k]["v3_weight"] == 0 else report.BLUE for k in keys], height=.62)
        for i, v in enumerate(values):
            ax.text(v + 1, i, f"{v:.2f}", va="center", fontsize=10)
        ax.set_xlim(0, 116); ax.set_xticks([0, 25, 50, 75, 100]); ax.set_xlabel("Final full-test percentage")
        ax.set_title(title, fontsize=12, loc="left", pad=12)
        ax.set_yticks(y, [f'{k} / {"off" if records[k]["v3_weight"] == 0 else "on"}' for k in keys])
        ax.spines[["top", "right"]].set_visible(False)
        ax.grid(axis="x", alpha=.15); ax.set_axisbelow(True)
    axes[0].invert_yaxis()
    report.finish_plot(fig, "outcomes")


def all_table(records):
    rows = []
    for key, r in records.items():
        rows.append([report.reference(key), f'{r["k"]}:22', r["palette"], "Old + new" if r["replay"] else "New only",
                     "On" if r["v3_weight"] else "Off", f'{r["final"]["step"]//1000}k',
                     button(r, "final", "new"), button(r, "final", "old"), button(r, "final", "purity")])
    return report.table(["Run", "K:C", "Styles", "Training content", "V3 loss", "Steps", "Final new", "Final old", "Joint purity"],
                        rows, numeric={1, 5, 6, 7, 8}, table_class="content-summary")


def main():
    if not os.environ.get("SLURM_JOB_ID"):
        raise SystemExit("Use a SLURM allocation; do not run Python on the login node")
    ASSETS.mkdir(parents=True, exist_ok=True); (DATA / "runs").mkdir(parents=True, exist_ok=True)
    report.ASSETS = ASSETS
    report.configure_plots()
    records, provenance = get_records()
    source_assets = ROOT / "reports/2026-10-25-one-image-adaptation-and-arithmetic/assets"
    for name in ("report.css", "report.js"):
        shutil.copy2(source_assets / name, ASSETS / name)
    shutil.copy2(ROOT / "scripts/report_templates/20261102.css", ASSETS / "content.css")
    visuals = galleries(records, provenance)
    diagrams(); data_examples(records, provenance); overview(records)
    fields = {}
    for group, keys in GROUPS.items():
        fields[f"table{group}"] = result_table(records, keys)
        fields[f"health{group}"] = health_table(records, keys)
        fields[f"losses{group}"] = switches(records, keys)
    fields["all_table"] = all_table(records)
    for key in ("N03", "N05", "N07", "N09"):
        fields[f"recon_{key}"] = next(p["src"] for p in visuals[key]["best"]["plots"] if p["id"] == "new-recon")
    details = []
    for key, r in records.items():
        details.append(f'<details id="run-{key}"><summary>{key} / {html.escape(r["label"])}</summary>'
            f'<p class="run-name">{r["name"]}</p><p>Best step {r["best"]["step"]:,}; '
            f'forward: {r["forward"]}; image-EMA K{r["k"]}; seed 0.</p>'
            f'<p><a href="data/runs/{key}.json">Results and count matrices</a> &middot; '
            f'<a href="data/runs/{key}.yaml">Resolved config</a></p></details>')
    fields["run_details"] = "\n".join(details)
    (OUT / "index.html").write_text(Template((ROOT / "scripts/report_templates/20261102.html").read_text()).substitute(fields))
    report.save_json(DATA / "results.json", records); report.save_json(DATA / "provenance.json", provenance)
    rows = []
    for key, r in records.items():
        for state in ("baseline", "best", "final"):
            rows.append(dict(run=key, run_name=r["name"], state=state, k=r["k"], palette=r["palette"],
                replay=r["replay"], v3_weight=r["v3_weight"], **{f: r[state][f] for f in
                ("step", "new", "old", "purity", "joint_majority", "active_codes", "perplexity", "new_recon", "old_recon")}))
    with (DATA / "results.csv").open("w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=list(rows[0])); w.writeheader(); w.writerows(rows)
    (OUT / "README.txt").write_text("Open index.html after downloading this entire folder. No server or internet is needed.\n"
        "English evidence report, November 2, 2026. Ten formal runs; no new model evaluation.\n"
        "Best = minimum new-validation reconstruction MSE, not maximum recognition.\n"
        "The new-style/new-content-only control has not been run. K22/K32 is not a matched capacity-only contrast.\n"
        "Rebuild on a compute node: python scripts/build_newcontent_report.py\n"
        "Export framework PNG and validate the detached package (Playwright + Chrome):\n"
        "python scripts/check_newcontent_report.py reports/2026-11-02-new-content-finetuning-and-codebook-capacity --screenshots runs/posthoc/content-report-browser-check\n")
    for name in ("model_full_finetuning.svg", "loss_dictionary.svg", "loss_dictionary.png"):
        shutil.copy2(ASSETS / name, ROOT / "research/figures" / f"2026-11-02-newcontent-{name}")
    print(f"Built {OUT}: {len(records)} runs, balanced full-test counts and current-map recognition verified")


if __name__ == "__main__":
    main()
