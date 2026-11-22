"""Build the offline RD-V3 report from a read-only evidence snapshot.

Use --evidence for a staged copy of the two repositories' experiment artifacts.
Without it, read artifacts in place. On MBZU, run the builder through Slurm.
"""
import argparse
import csv
from functools import lru_cache
from hashlib import sha256
from html import escape
import json
import math
from pathlib import Path
import shutil
from string import Template

import build_oct25_report as report
import matplotlib.pyplot as plt
import numpy as np
import yaml


ROOT = Path(__file__).resolve().parents[1]
NAME = "2026-11-22-rd-v3-source-age-and-ood-transfer"
AGES = (1, 5, 20, 50, 100)
STATES = ("baseline", "best", "final")
TASKS = {
    "newstyle": ("S", "New style", "OOD fixed-map", "Seen fixed-map", 241768,
                 "20261021-1730__hex_rank2_v3only_ood_randomtriplet_struct0_bs170_s0_10k"),
    "newcontent": ("C", "New content", "New A–F", "Old glyphs", 259191,
                   "20261101-1634__hex_rank2_newcontent_k32_mixed_replay1_v3loss0_s0_10k"),
    "content_style": ("J", "New content + style", "New A–F", "Old glyphs in new colors", 259544,
                      "20261101-2151__hex_rank2_allcontent_ood_k32_mixed_replay1_v3loss0_s0_10k"),
}
TEACHER = "20261008-1623__VVI-HEX-K16-MEAN-RANK2-S0"
PAIR = tuple(f"20261120-0935__VVI-IBI-RD-HEX-RANK2-LR{lr}-S0" for lr in ("1E4", "3E4"))
REPLICA = "20261121-1519__VVI-IBI-RD-HEX-RANK2-LR1E4-S0-50E"
CONTINUATION = "20261122-1434__VVI-IBI-RD-HEX-RANK2-LR1E4-S0-100E-R1"
RETRY_RECEIPT = "v5/runs/campaigns/20261122-1434_rd_e100_and_e005_retry/slurm_jobs.tsv"
ORIGINAL_RECEIPT = "v5/runs/campaigns/20261121_rd_source_age/submitted_jobs.json"
FAILED = "v5/runs/20261121-1519__ibi_rd_e005_content_style_v3loss0_s0_10k/slurm.log"
STYLE_ASSETS = "v5/reports/2026-11-02-new-content-finetuning-and-codebook-capacity/assets"
GALLERIES = {
    "newstyle": (
        ("ood-match", "ood_code_match", "OOD fixed code match"),
        ("old-match", "source_code_match", "Seen fixed code match"),
        ("ood-recon", "ood_reconstruction", "OOD reconstruction"),
        ("old-recon", "source_reconstruction", "Seen reconstruction"),
    ),
    "expansion": (
        ("new-match", "new_confusion", "New code match"),
        ("old-match", "old_confusion", "Old code match"),
        ("joint-match", "joint_code_match", "Joint code usage"),
        ("new-recon", "new_reconstruction", "New reconstruction"),
        ("old-recon", "old_reconstruction", "Old reconstruction"),
        ("atoms", "codebook_reconstruction", "All code slots"),
    ),
}


def read_rows(path, delimiter=","):
    with path.open(newline="") as stream:
        return list(csv.DictReader(stream, delimiter=delimiter))


def path_digest(paths):
    if len(set(paths)) != len(paths):
        raise ValueError("Duplicate evaluation pages")
    return sha256("\n".join(sorted(paths)).encode()).hexdigest()


def close(actual, saved):
    if not math.isclose(actual, saved, abs_tol=1e-10):
        raise ValueError(f"Metric does not reproduce from saved counts: {actual} vs {saved}")


def style_metrics(row):
    metrics = {}
    for prefix, name, total in (("primary", "ood_test", 32768), ("retention", "seen_test", 160000)):
        data = row[name]
        if data["all_total"] != total:
            raise ValueError(f"Unexpected {name} test size")
        close(np.trace(data["fixed_confusion"]) / total, data["fixed_all_accuracy"])
        metrics[prefix] = data["fixed_all_accuracy"]
        metrics[f"{prefix}_current"] = data["all_accuracy"]
        metrics[f"{prefix}_test_pages_sha256"] = path_digest([page["page_path"] for page in data["page_records"]])
        metrics[f"{prefix}_confusion"] = data["fixed_confusion"]
    metrics["purity"] = row["ood_test"].get("code_purity")
    metrics["active_codes"] = row["ood_test"]["active_codes"]
    metrics["perplexity"] = row["ood_test"]["usage_perplexity"]
    metrics["validation_recon"] = row["ood_val_v3_loss"]["v3_recon_loss"]
    return metrics


def expansion_metrics(row):
    counts = np.asarray(row["joint_test"]["counts"], dtype=np.int64)
    calibration = np.asarray(row["mapping"]["counts"], dtype=np.int64)
    mapping = row["mapping"]["code_to_label"]
    if counts.shape != (22, 32) or not np.all(counts.sum(axis=1) == 2048):
        raise ValueError("Full joint test is not balanced over 22 labels")
    if calibration.shape != counts.shape or not np.all(calibration.sum(axis=1) == 128):
        raise ValueError("Train mapping calibration is not balanced")
    purity = counts.max(axis=0).sum() / counts.sum()
    close(purity, row["joint_test"]["code_purity"])
    metrics = {"purity": float(purity), "counts": counts.tolist(), "mapping": mapping,
               "active_codes": int(np.count_nonzero(counts.sum(axis=0))),
               "perplexity": row["joint_test"]["usage_perplexity"],
               "old_initial_map": row["old_test"]["fixed_old_accuracy"]}
    for prefix, name, start, end in (("primary", "new_test", 16, 22), ("retention", "old_test", 0, 16)):
        test = row[name]
        expected_n = (end - start) * 2048
        if test["count"] != expected_n:
            raise ValueError(f"Unexpected {name} test size")
        correct = sum(counts[label, code] for code, label in enumerate(mapping) if start <= label < end)
        close(correct / expected_n, test["majority_recognition"])
        metrics[prefix] = test["majority_recognition"]
        metrics[f"{prefix}_test_pages_sha256"] = path_digest(test["page_paths"])
        metrics[f"{prefix}_recon"] = test["losses"]["recon_loss"]
        metrics[f"{prefix}_confusion"] = test["confusion"]
    return metrics


def collect_runs(evidence, data):
    original = report.read_json(evidence / ORIGINAL_RECEIPT)["jobs"]
    retries = read_rows(evidence / RETRY_RECEIPT, "\t")
    retry = next(row for row in retries if row["task"] == "content_style" and row["prerequisite"] == "-")
    source = next(row for row in retries if row["task"] == "source")
    e100 = {row["task"]: row for row in retries if row["prerequisite"] == source["job_id"]}
    if set(e100) != set(TASKS):
        raise ValueError("The E100 source job must have all three dependent OOD tasks")
    records = {}
    for task, (prefix, title, _, _, reference_job, reference_name) in TASKS.items():
        matched_pages = None
        for age in (None, *AGES):
            key = f"{prefix}{age:03}" if age is not None else f"{prefix}-V3"
            name = f"20261121-1519__ibi_rd_e{age:03}_{task}_v3loss0_s0_10k" if age is not None else reference_name
            if age == 100:
                name, job = e100[task]["run_name"], int(e100[task]["job_id"])
            elif age == 5 and task == "content_style":
                name, job = retry["run_name"], int(retry["job_id"])
            else:
                job = int(original[name]["job_id"]) if age is not None else reference_job
            base = evidence / "v5/runs" / name
            cfg_file, metrics_file, summary_file = (base / x for x in ("config.yaml", "metrics.csv", "adaptation_summary.json"))
            summary = report.read_json(summary_file)
            config = yaml.safe_load(cfg_file.read_text())
            validation = [(float(row["val_objective"]), int(row["step"])) for row in read_rows(metrics_file)
                          if int(row["step"]) > 0]
            objective, step = min(validation)
            if (step != summary["best_step"] or step != summary["best"]["step"]
                    or summary["baseline"]["step"] != 0 or summary["final"]["step"] != 10000
                    or config["seed"] != 0 or config["finetune_structure_loss_weight"] != 0):
                raise ValueError(f"Unexpected training or checkpoint protocol in {name}")
            close(objective, summary["best_label_free_val_objective"])
            expected_source = age - 1 if age is not None else 59
            source_checkpoint = config["v3_checkpoint"]
            if not source_checkpoint.endswith(f"epoch{expected_source}.pt"):
                raise ValueError(f"Unexpected source age in {name}: {source_checkpoint}")
            if age == 100 and not source_checkpoint.endswith(f"/{source['run_name']}/cp_snapshot_epoch99.pt"):
                raise ValueError(f"E100 does not use the registered permanent snapshot in {name}")
            scorer = style_metrics if task == "newstyle" else expansion_metrics
            record = {"id": key, "task": task, "title": title, "age": age, "job": job,
                      "name": name, "source_checkpoint": source_checkpoint, "best_objective": objective,
                      "inputs": {str(p.relative_to(evidence)): report.digest(p) for p in (cfg_file, metrics_file, summary_file)}}
            for state in STATES:
                row = summary[state]
                state_metrics = scorer(row)
                pages = (state_metrics["primary_test_pages_sha256"], state_metrics["retention_test_pages_sha256"])
                matched_pages = matched_pages or pages
                if pages != matched_pages:
                    raise ValueError(f"Test pages differ within {title}: {key} {state}")
                record[state] = {"step": row["step"], **state_metrics}
            shutil.copy2(cfg_file, data / "runs" / f"{key}.yaml")
            shutil.copy2(metrics_file, data / "runs" / f"{key}-metrics.csv")
            records[key] = record
    return records


def gallery_assets(evidence, out, records):
    galleries = {}
    copied = []
    target = out / "assets/checkpoints"
    target.mkdir()
    for key, r in records.items():
        entries = {}
        is_style = r["task"] == "newstyle"
        plots = GALLERIES["newstyle" if is_style else "expansion"]
        for state in STATES:
            m = r[state]
            step = m["step"]
            tag = "baseline" if state == "baseline" else f"{state}_step_{step:08d}"
            _, _, first, second, *_ = TASKS[r["task"]]
            caption = (f"Held-out test / {first} {report.percent(m['primary'])}, "
                       f"{second} {report.percent(m['retention'])}. "
                       "Figures show saved validation examples and code assignments.")
            selected = []
            for pid, stem, label in plots:
                suffix = "_fixed" if is_style and pid.endswith("-match") else ""
                src = evidence / "v5/runs" / r["name"] / "vis" / f"{stem}_{tag}{suffix}.png"
                digest = report.digest(src)
                dst = target / f"{digest[:24]}.png"
                if not dst.exists():
                    shutil.copy2(src, dst)
                path = dst.relative_to(out).as_posix()
                copied.append({"source": str(src.relative_to(evidence)), "path": path, "sha256": digest})
                selected.append({"id": pid, "label": label, "src": path,
                                 "description": f"{label} / {state} at step {step:,}, using saved validation output."})
            entries[state] = {"title": f"{key} / {state} / step {step:,}", "run": r["name"],
                              "context": caption, "plots": selected}
        galleries[key] = entries
    framework = {"title": "RD-V3 training", "context": "A frozen V3 provides content and style targets on the same source image.",
                 "plots": [{"id": "model", "label": "Framework", "src": "assets/rd-v3-training.png",
                            "description": "The student minimizes reconstruction, commitment and two variance-normalized embedding errors."}]}
    (out / "assets/visualizations.js").write_text("window.REPORT_VISUALS = " + json.dumps(galleries) +
                                                  ";\nwindow.REPORT_FRAMEWORK = " + json.dumps(framework) + ";\n")
    report.save_json(out / "data/visualizations.json", galleries)
    return copied


@lru_cache(maxsize=None)
def source_history(path):
    codebook = {int(r["epoch"]): r for r in read_rows(path / "codebook_epoch_history.csv")}
    loss = {int(r["epoch"]): r for r in read_rows(path / "loss_epoch_history.csv") if r["partition"] == "val"}
    probes = {int(r["epoch"]): r for r in read_rows(path / "disentanglement_probe_history.csv")}
    return {e: {"epoch": e, "completed_epochs": e + 1, "step": int(loss[e]["global_step"]),
                "recon": float(loss[e]["recon_loss"]), "total": float(loss[e]["total_loss"]),
                "one_to_one": float(codebook[e]["one_to_one_accuracy"]),
                "purity": float(codebook[e]["codebook_purity"]),
                "active": int(codebook[e]["active_codes"]),
                "content_to_style": float(probes[e]["zc_pre_vq_style_whitened_accuracy"]),
                "style_to_content": float(probes[e]["zs_content_whitened_accuracy"]),
                "vq_to_style": float(probes[e]["ec_vq_style_accuracy"])}
            for e in sorted(codebook.keys() & loss.keys() & probes.keys())}


def source_tables(evidence, data, snapshot):
    paths = evidence / "variance-versus-invariance/logs"
    source_files = ("config.yaml", "codebook_epoch_history.csv", "loss_epoch_history.csv",
                    "disentanglement_probe_history.csv", "distillation_protocol.json",
                    "current_checkpoint.json", "best_validation_loss.json", "resume_lineage.json")
    source_provenance = {}
    for label, name in (("teacher", TEACHER), ("lr1e4", PAIR[0]), ("lr3e4", PAIR[1]),
                        ("replica", REPLICA), ("continuation", CONTINUATION)):
        dest = data / "source" / label
        dest.mkdir(parents=True)
        for fname in source_files:
            src = paths / name / fname
            if src.is_file():
                shutil.copy2(src, dest / fname)
                source_provenance[str(src.relative_to(evidence))] = report.digest(src)
    audit = paths / "rd_hex_acceptance_20261121/summary.json"
    shutil.copy2(audit, data / "source/independent-source-audit.json")
    source_provenance[str(audit.relative_to(evidence))] = report.digest(audit)
    metadata = report.read_json(paths / REPLICA / "distillation_protocol.json")
    audit_rows = report.read_json(audit)
    if len(audit_rows) != 4 or not all(row["basic_source_gate"] for row in audit_rows):
        raise ValueError("Source pair GPU re-audit is incomplete")
    rows = [("Original V3 teacher", "Fixed teacher", source_history(paths / TEACHER)[59])]
    for lr, run in zip(("1e−4", "3e−4"), PAIR):
        hist = source_history(paths / run)
        ep = report.read_json(paths / run / "best_validation_loss.json")["epoch"]
        rows += [(f"RD-V3 · {lr}", "Min. val RD", hist[ep]), (f"RD-V3 · {lr}", "Final", hist[199])]
    pair_rows = [[name, role, str(m["epoch"]), f'{m["recon"]:.5f}', report.percent(m["one_to_one"]),
                  report.percent(m["purity"]), report.percent(m["content_to_style"]),
                  report.percent(m["style_to_content"])] for name, role, m in rows]
    parent = source_history(paths / REPLICA)
    continuation = source_history(paths / CONTINUATION)
    latest_epoch = int(snapshot[-1].split(",")[2])
    latest = continuation[latest_epoch]
    if latest["completed_epochs"] != 100 or latest["step"] != 250000 or "exit_code=0" not in snapshot:
        raise ValueError("The source continuation must finish epoch 100 with an exit-0 receipt")
    checkpoints = parent | continuation
    ages = [checkpoints[a - 1] for a in AGES]
    age_rows = [[str(m["completed_epochs"]), str(m["epoch"]), f'{m["step"]:,}',
                 f'{m["recon"]:.5f}', report.percent(m["one_to_one"]), str(m["active"]),
                 report.percent(m["content_to_style"]), report.percent(m["vq_to_style"])] for m in ages]
    return (
        report.table(["Model", "State", "File epoch", "Recon MSE", "1:1", "Purity", "Raw content → style", "Style → content"],
                     pair_rows, numeric=set(range(2, 8))),
        report.table(["Completed epochs", "File epoch", "Updates", "Recon MSE", "1:1", "Active VQ", "Raw content → style", "VQ → style"],
                     age_rows, numeric=set(range(1, 8))),
        parent, {e: m for e, m in continuation.items() if 50 <= e <= latest_epoch},
        metadata["calibration"], latest, source_provenance,
    )


def target_table(records, task):
    prefix, _, primary, retention, *_ = TASKS[task]
    domain = "ood" if task == "newstyle" else "new"
    def button(r, state, field, tab):
        if r[state][field] is None:
            return "&mdash;"
        val = report.percent(r[state][field])
        return (f'<button type="button" class="metric" data-run="{r["id"]}" data-state="{state}" data-domain="{tab}" '
                f'aria-label="{r["id"]}, {state}, {field}, {val}: checkpoint figures">{val}</button>')
    rows = []
    for key in (f"{prefix}-V3", *(f"{prefix}{a:03}" for a in AGES)):
        r = records[key]
        name = "Original V3 (reference)" if r["age"] is None else f'RD-V3 · {r["age"]} ep.'
        rows.append([report.reference(key) + " " + name, button(r, "baseline", "primary", domain),
                     button(r, "best", "primary", domain), f'{r["best"]["step"]:,}',
                     button(r, "final", "primary", domain), button(r, "final", "retention", "old"),
                     button(r, "final", "purity", domain if task == "newstyle" else "joint")])
    result = report.table(["Source", f"Before · {primary}", f"Best · {primary}", "Best step",
                           f"Final · {primary}", f"Final · {retention}", "Final code purity"], rows,
                          classes=["baseline-row"] + [""] * len(AGES), table_class="rd-results")
    health = []
    for r in records.values():
        if r["task"] != task:
            continue
        for state in ("best", "final"):
            m = r[state]
            test_recon = m.get("primary_recon", m.get("validation_recon"))
            extra = [report.percent(m["old_initial_map"])] if task != "newstyle" else []
            health.append([report.reference(r["id"]) + f" / {state}", f'{m["step"]:,}',
                           button(r, state, "retention", "old"), button(r, state, "purity", domain if task == "newstyle" else "joint"),
                           f'{test_recon:.5f}', f'{m["active_codes"]}', f'{m["perplexity"]:.2f}', *extra])
    header = ["Checkpoint", "Step", retention, "Code purity",
              "OOD val recon MSE" if task == "newstyle" else "New test recon MSE",
              "Active codes", "Perplexity"]
    if task != "newstyle":
        header += ["Old initial map"]
    return result, report.table(header, health)


def save_plot(fig, out, stem):
    fig.savefig(out / "assets" / f"{stem}.svg", bbox_inches="tight", metadata={"Date": "2026-11-22"})
    fig.savefig(out / "assets" / f"{stem}.png", bbox_inches="tight", dpi=170)
    plt.close(fig)


def charts(out, records, parent, continuation):
    report.configure_plots()
    fig, axes = plt.subplots(1, 3, figsize=(12.8, 4), sharey=True, layout="constrained")
    for ax, (prefix, title, _, _, _, _) in zip(axes, TASKS.values()):
        baseline = [100 * records[f"{prefix}{a:03}"]["baseline"]["primary"] for a in AGES]
        final = [100 * records[f"{prefix}{a:03}"]["final"]["primary"] for a in AGES]
        ref = 100 * records[f"{prefix}-V3"]["final"]["primary"]
        ax.axhline(ref, linestyle="--", color=report.RUST, linewidth=1.3, label="Original V3, final")
        ax.plot(AGES, baseline, "o:", color=report.BLUE, label="Before fine-tuning")
        ax.plot(AGES, final, "o-", color=report.TEAL, linewidth=2.1, label="RD-V3, final")
        ax.set_title(title, loc="left", fontsize=13, weight="bold")
        ax.set_xticks(AGES, [str(a) for a in AGES])
        ax.set_xlabel("Completed source epochs")
        ax.set_ylim(0, 106)
        ax.grid(axis="y", alpha=.17)
    axes[0].set_ylabel("Test recognition (%)")
    axes[-1].legend(loc="lower right", fontsize=9, frameon=False)
    save_plot(fig, out, "transfer-by-source-age")

    fig, axes = plt.subplots(1, 2, figsize=(12.8, 3.65), layout="constrained")
    for ax, field, title in zip(axes, ("recon", "one_to_one"), ("Source validation reconstruction MSE", "Source validation one-to-one accuracy")):
        is_accuracy = field == "one_to_one"
        scale = 100 if is_accuracy else 1
        for values, color, name in ((parent, report.TEAL, "50-epoch replica"),
                                    (continuation, report.BLUE, "50 → 100 continuation")):
            ax.plot([e + 1 for e in values], [v[field] * scale for v in values.values()],
                    color=color, linewidth=1.5, label=name)
        checkpoints = parent | continuation
        ax.scatter(AGES, [checkpoints[a - 1][field] * scale for a in AGES], zorder=4, color=report.RUST, s=24,
                   label="Completed OOD source ages")
        ax.axvline(50, linewidth=.8, linestyle=":", color=report.RUST)
        ax.set_title(title, loc="left", fontsize=12, weight="bold")
        ax.set_xlabel("Completed source epochs")
        ax.grid(axis="y", alpha=.17)
    axes[0].legend(fontsize=8, frameon=False)
    axes[1].set_ylabel("Accuracy (%)")
    save_plot(fig, out, "source-validation")


def evidence_details(records):
    details = []
    for r in records.values():
        k = r["id"]
        details.append(f'<details id="run-{k}"><summary>{k} / {escape(r["title"])} / Slurm {r["job"]}</summary>'
                       f'<p class="run-name">{escape(r["name"])}</p>'
                       f'<p>Source: <code>{escape(r["source_checkpoint"])}</code></p>'
                       f'<p><a href="data/runs/{k}.yaml">Resolved config</a> · '
                       f'<a href="data/runs/{k}-metrics.csv">Training and validation history</a> · '
                       f'<a href="data/runs/{k}.json">Checkpoint results and count matrices</a></p></details>')
    return "\n".join(details)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--evidence", type=Path, default=ROOT.parent)
    parser.add_argument("--snapshot", type=Path, required=True, help="Capture time, revision IDs, Slurm queue, latest source CSV row")
    parser.add_argument("--out", type=Path, default=ROOT / "reports" / NAME)
    args = parser.parse_args()
    evidence, out = args.evidence.resolve(), args.out.resolve()
    data = out / "data"
    (data / "runs").mkdir(parents=True)
    (out / "assets").mkdir()
    snapshot = args.snapshot.read_text().splitlines()
    for n in ("report.css", "report.js"):
        shutil.copy2(evidence / STYLE_ASSETS / n, out / "assets" / n)
    shutil.copy2(ROOT / "research/figures/2026-11-22-rd-v3-training.png", out / "assets/rd-v3-training.png")
    shutil.copy2(ROOT / "scripts/report_templates/20261122-rd-v3.css", out / "assets/rd-v3.css")
    shutil.copy2(args.snapshot, data / "snapshot.txt")
    for src, name in ((ORIGINAL_RECEIPT, "initial-job-receipt.json"), (RETRY_RECEIPT, "follow-up-jobs.tsv"), (FAILED, "312990-failure.txt")):
        shutil.copy2(evidence / src, data / name)
    shutil.copy2(ROOT / "research/directions/RQ6_INDUCTIVE_BIAS_PERSISTENCE.md", data / "rq6-protocol.md")
    records = collect_runs(evidence, data)
    copied = gallery_assets(evidence, out, records)
    pair, ages, parent, continued, calibration, latest, source = source_tables(evidence, data, snapshot)
    charts(out, records, parent, continued)
    fields = {"pair": pair, "ages": ages, "details": evidence_details(records),
              "snapshot": escape(snapshot[0]), "completed_source": latest["completed_epochs"],
              "source_updates": f'{latest["step"]:,}', "style_variance": f'{calibration["style_variance"]:.6f}',
              "content_variance": f'{calibration["content_variance"]:.6f}',
              "source_final_recon": f'{latest["recon"]:.5f}',
              "retry_score": f'{100 * records["J005"]["final"]["primary"]:.2f}%'}
    for label, key, metric in (
        ("style", "S100", "primary"), ("seen", "S100", "retention"),
        ("content", "C100", "primary"), ("content_old", "C100", "retention"),
        ("content_purity", "C100", "purity"), ("joint", "J100", "primary"),
        ("joint_purity", "J100", "purity"),
    ):
        fields[f"e100_{label}"] = f'{100 * records[key]["final"][metric]:.2f}%'
    for task in TASKS:
        fields[task], fields[f"{task}_health"] = target_table(records, task)
    (out / "index.html").write_text(Template((ROOT / "scripts/report_templates/20261122-rd-v3.html").read_text()).substitute(fields))
    report.save_json(data / "results.json", records)
    flat = []
    for key, r in records.items():
        report.save_json(data / "runs" / f"{key}.json", r)
        for state in STATES:
            m = r[state]
            flat.append({"run": key, "task": r["task"], "source_completed_epochs": r["age"], "slurm_job": r["job"],
                         "state": state, **{f: m.get(f) for f in ("step", "primary", "retention", "purity", "active_codes",
                              "perplexity", "primary_current", "retention_current", "old_initial_map",
                              "primary_recon", "retention_recon", "validation_recon")}})
    with (data / "results.csv").open("w", newline="") as stream:
        writer = csv.DictWriter(stream, fieldnames=list(flat[0]))
        writer.writeheader()
        writer.writerows(flat)
    report.save_json(data / "provenance.json", {"capture": snapshot[0], "v5_git_head": snapshot[1], "vvi_git_head": snapshot[2],
                     "source": source, "inputs": {k: r["inputs"] for k, r in records.items()},
                     "copied_figures": copied, "audit": "Validation-selected checkpoints, mapping counts and matched full-test IDs verified."})
    (out / "README.txt").write_text(
        "Open index.html in a browser after extracting the entire folder. All evidence is local.\n"
        "English evidence report, November 22, 2026. 15 completed RD-V3 fine-tunes plus 3 matched original V3 references.\n"
        f"Evidence capture: {snapshot[0]}. The 100-epoch continuation and all E100 fine-tunes are complete.\n"
        "Percentages in the tables are held-out tests. Click a percentage for its saved validation gallery.\n"
        "See data/provenance.json for artifact hashes and data/results.csv for the numerical table.\n")
    print(f"Built {out} with {len(records)} runs, {len(copied)} checkpoint figure references and verified test pools.")


if __name__ == "__main__":
    main()
