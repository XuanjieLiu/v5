from __future__ import annotations

import csv
import json
import math
import shutil
from pathlib import Path

import yaml


ROOT = Path(__file__).resolve().parents[1]
RUNS_DIR = ROOT / "runs"
RECORDS_DIR = ROOT / "experiment_records"
KEY_RUNS_DIR = RECORDS_DIR / "key_runs"
MANIFEST_PATH = RECORDS_DIR / "run_manifest.csv"
RESEARCH_DIR = ROOT / "research"


KEY_RUN_NOTES = {
    "lf_direct_vq_plus_mse_ste_5000_20260622": "Direct VQ-Plus full-table baseline.",
    "dvq_fixed_ratio01_h2048x3_c01_lr1e4_5000_20260623": "Direct VQ-Plus small-split overfit, 2048x3.",
    "dvq_fixed_ratio01_h4096x4_c01_lr1e4_5000_20260623": "Direct VQ-Plus small-split overfit, 4096x4; train target reached.",
    "dvq_fixed_ratio03_h2048x3_c01_lr1e4_5000_20260623": "Direct VQ-Plus 30 percent split capacity screen, 2048x3.",
    "dvq_fixed_ratio03_h4096x4_c01_lr1e4_5000_20260623": "Direct VQ-Plus 30 percent split capacity screen, 4096x4.",
    "dvq_fixed_expcommit_c0_lr1e4_3000_20260623": "Direct VQ-Plus explicit commit sweep.",
    "dvq_fixed_expcommit_c001_lr1e4_3000_20260623": "Direct VQ-Plus explicit commit sweep.",
    "dvq_fixed_expcommit_c003_lr1e4_3000_20260623": "Direct VQ-Plus explicit commit sweep.",
    "dvq_fixed_expcommit_c01_lr1e4_3000_20260623": "Direct VQ-Plus explicit commit sweep.",
    "dvq_fixed_expcommit_c0_lr3e4_3000_20260623": "Direct VQ-Plus explicit commit/LR sweep.",
    "dvq_fixed_raw1_vq0_c0_lr1e4_3000_20260623": "Direct VQ-Plus raw-target sweep.",
    "dvq_fixed_raw1_vq1_c0_lr1e4_3000_20260623": "Direct VQ-Plus raw-target sweep.",
    "dvq_fixed_raw1_vq0_c01_lr1e4_3000_20260623": "Direct VQ-Plus raw-target/commit sweep.",
    "dvq_fixed_raw1_vq1_c01_lr1e4_3000_20260623": "Direct VQ-Plus raw-target/commit sweep.",
    "dvq_fixed_raw1_vq0_c0_lr3e4_3000_20260623": "Direct VQ-Plus raw-target/LR sweep.",
    "lf_vq_ce_hard_200_20260621": "Hard target-image VQ CE 200-step screen.",
    "lf_vq_ce_soft_200_20260621": "Soft target-image VQ CE 200-step screen.",
    "lf_vq_ce_hard_1000_20260621": "Hard target-image VQ CE 1000-step run.",
    "lf_vq_ce_hard_resume5k_20260621": "Hard target-image VQ CE 5000-step best number run.",
    "lf_vq_ce_hard_lr3e5_from5k_to6k_20260622": "Hard target-image VQ CE lower-LR continuation.",
    "lf_vq_ce_hard_big_2000_20260622": "Hard target-image VQ CE bigger plus-net screen.",
    "lf_pca_d2_mse_ste_200_20260621": "PCA d=2 MSE+STE screen.",
    "lf_pca_d4_mse_ste_200_20260621": "PCA d=4 MSE+STE screen.",
    "lf_pca_d8_mse_ste_200_20260621": "PCA d=8 MSE+STE screen.",
    "lf_learned_d2_recon_mse_ste_200_20260621": "Learned projector d=2 recon+MSE+STE screen.",
    "lf_learned_d4_recon_mse_ste_200_20260621": "Learned projector d=4 recon+MSE+STE screen.",
    "lf_learned_d8_recon_mse_ste_200_20260621": "Learned projector d=8 recon+MSE+STE screen.",
    "20260626-1344__dvq_l1_h4096x4_lr3e4_50k": "Formal C512 Direct VQ-Plus MSE+L1 evidence.",
    "20260628-0743__ssj_vq_plus_h4096x4_lr3e4_msel1_v3w30_frozencb_30k": "Formal frozen-codebook SSJ evidence.",
    "20260628-1927__ssj_vq_plus_h4096x4_lr3e4_msel1_v3w30_open_cb_100k": "Formal open-codebook SSJ negative.",
    "20260807-1502__VVI-RQ13-K104-D4-NATIVE-PROBE-S0": "Formal K104 native-D4 addition probe.",
    "20260807-1502__VVI-RQ13-K104-D8-NATIVE-PROBE-S0": "Formal K104 native-D8 addition probe.",
    "20260809-1744__agusa_c128_k26_hardce_teacher_20k": "Formal AGUSA categorical Teacher A; gate passed.",
    "20260809-2027__agusa_c128_ood_zero_shot_s0": "Formal AGUSA OOD zero-shot baseline; task gate passed.",
    "20260809-2027__agusa_c128_k26_nearestvq_teacherB_20k": "Formal matched nearest-VQ Teacher B; gate failed.",
}


FIELDS = [
    "run_name",
    "run_type",
    "run_class",
    "adaptation_mode",
    "is_key_run",
    "note",
    "config_path",
    "metrics_path",
    "summary_path",
    "source_v3_checkpoint",
    "source_plus_checkpoint",
    "num_metric_rows",
    "final_step",
    "train_count",
    "eval_count",
    "best_train_number_step",
    "best_train_number_accuracy",
    "best_train_code_step",
    "best_train_code_accuracy",
    "best_eval_number_step",
    "best_eval_number_accuracy",
    "best_eval_code_step",
    "best_eval_code_accuracy",
    "best_eval_loss_step",
    "best_eval_loss",
    "final_train_number_accuracy",
    "final_train_code_accuracy",
    "final_eval_number_accuracy",
    "final_eval_code_accuracy",
    "final_eval_loss",
    "best_val_au_step",
    "best_val_au_accuracy",
    "best_val_objective_step",
    "best_val_objective",
    "final_val_au_accuracy",
    "final_val_az_accuracy",
    "final_val_objective",
    "final_codebook_max_abs_drift",
    "final_plus_max_abs_drift",
    "baseline_ood_val_au_accuracy",
    "baseline_ood_test_au_accuracy",
    "baseline_ood_test_az_accuracy",
    "baseline_seen_test_au_accuracy",
    "final_ood_test_au_accuracy",
    "final_ood_test_az_accuracy",
    "final_seen_test_au_accuracy",
    "delta_ood_test_au",
    "delta_ood_test_az",
    "seen_retention_delta_au",
    "summary_best_label_free_val_objective",
    "summary_codebook_max_abs_drift",
    "summary_plus_max_abs_drift",
]


def read_metrics(path: Path) -> list[dict[str, str]]:
    if not path.exists():
        return []
    with path.open(newline="", encoding="utf-8") as f:
        return list(csv.DictReader(f))


def read_config(path: Path) -> dict:
    if not path.exists():
        return {}
    with path.open(encoding="utf-8") as handle:
        payload = yaml.safe_load(handle)
    return payload if isinstance(payload, dict) else {}


def read_json(path: Path) -> dict:
    if not path.exists():
        return {}
    payload = json.loads(path.read_text(encoding="utf-8"))
    return payload if isinstance(payload, dict) else {}


def nested_scalar(payload: dict, *keys: str) -> str:
    value = payload
    for key in keys:
        if not isinstance(value, dict) or key not in value:
            return ""
        value = value[key]
    if value is None or isinstance(value, (dict, list)):
        return ""
    return str(value)


def optional_float(row: dict[str, str], key: str) -> float | None:
    try:
        value = float(row[key])
    except (KeyError, TypeError, ValueError):
        return None
    return value if math.isfinite(value) else None


def best_row(rows: list[dict[str, str]], key: str, *, maximize: bool) -> dict[str, str]:
    candidates = [row for row in rows if optional_float(row, key) is not None]
    if not candidates:
        return {}
    return (max if maximize else min)(
        candidates, key=lambda row: optional_float(row, key)
    )


def formal_ledger_text() -> str:
    paths = [RESEARCH_DIR / "ACTIVE_RUNS.md", RESEARCH_DIR / "ARCHIVE.md"]
    return "\n".join(path.read_text(encoding="utf-8") for path in paths if path.exists())


def classify_run(run_name: str, ledger_text: str) -> str:
    lowered = run_name.lower()
    if any(token in lowered for token in ("smoke", "gradcheck", "_tmp", "-tmp")):
        return "smoke"
    if f"`{run_name}`" in ledger_text:
        return "formal"
    return "exploratory"


def config_checkpoint(config: dict, resolved_key: str, source_key: str) -> str:
    value = config.get(resolved_key) or config.get(source_key) or ""
    return str(value) if value is not None else ""


def row_for_run(run_dir: Path, ledger_text: str) -> dict[str, str]:
    run_name = run_dir.name
    config_path = run_dir / "config.yaml"
    metrics_path = run_dir / "metrics.csv"
    summary_path = run_dir / "adaptation_summary.json"
    config = read_config(config_path)
    summary = read_json(summary_path)
    rows = read_metrics(metrics_path)
    run_type = "adaptation" if config.get("adaptation_mode") else "train"
    final = rows[-1] if rows else {}
    best_train_num = best_row(rows, "train_number_accuracy", maximize=True)
    best_train_code = best_row(rows, "train_code_accuracy", maximize=True)
    best_eval_num = best_row(rows, "eval_number_accuracy", maximize=True)
    best_eval_code = best_row(rows, "eval_code_accuracy", maximize=True)
    best_eval_loss = best_row(rows, "eval_loss", maximize=False)
    best_val_au = best_row(rows, "val_au_accuracy", maximize=True)
    best_val_objective = best_row(rows, "val_objective", maximize=False)
    resolved_teacher = config.get("resolved_teacher") or {}
    source_plus_checkpoint = config.get("source_plus_checkpoint") or resolved_teacher.get("path") or ""
    return {
        "run_name": run_name,
        "run_type": run_type,
        "run_class": classify_run(run_name, ledger_text),
        "adaptation_mode": str(config.get("adaptation_mode", "")),
        "is_key_run": "yes" if run_name in KEY_RUN_NOTES else "no",
        "note": KEY_RUN_NOTES.get(run_name, ""),
        "config_path": str(config_path.relative_to(ROOT)) if config_path.exists() else "",
        "metrics_path": str(metrics_path.relative_to(ROOT)) if metrics_path.exists() else "",
        "summary_path": str(summary_path.relative_to(ROOT)) if summary_path.exists() else "",
        "source_v3_checkpoint": config_checkpoint(config, "resolved_v3_checkpoint", "v3_checkpoint"),
        "source_plus_checkpoint": str(source_plus_checkpoint),
        "num_metric_rows": str(len(rows)),
        "final_step": final.get("step", str(config.get("max_steps", "")) if summary else ""),
        "train_count": final.get("train_count", ""),
        "eval_count": final.get("eval_count", ""),
        "best_train_number_step": best_train_num.get("step", ""),
        "best_train_number_accuracy": best_train_num.get("train_number_accuracy", ""),
        "best_train_code_step": best_train_code.get("step", ""),
        "best_train_code_accuracy": best_train_code.get("train_code_accuracy", ""),
        "best_eval_number_step": best_eval_num.get("step", ""),
        "best_eval_number_accuracy": best_eval_num.get("eval_number_accuracy", ""),
        "best_eval_code_step": best_eval_code.get("step", ""),
        "best_eval_code_accuracy": best_eval_code.get("eval_code_accuracy", ""),
        "best_eval_loss_step": best_eval_loss.get("step", ""),
        "best_eval_loss": best_eval_loss.get("eval_loss", ""),
        "final_train_number_accuracy": final.get("train_number_accuracy", ""),
        "final_train_code_accuracy": final.get("train_code_accuracy", ""),
        "final_eval_number_accuracy": final.get("eval_number_accuracy", ""),
        "final_eval_code_accuracy": final.get("eval_code_accuracy", ""),
        "final_eval_loss": final.get("eval_loss", ""),
        "best_val_au_step": best_val_au.get("step", ""),
        "best_val_au_accuracy": best_val_au.get("val_au_accuracy", ""),
        "best_val_objective_step": best_val_objective.get("step", ""),
        "best_val_objective": best_val_objective.get(
            "val_objective", nested_scalar(summary, "best_label_free_val_objective")
        ),
        "final_val_au_accuracy": final.get(
            "val_au_accuracy", nested_scalar(summary, "final", "ood_val", "au_accuracy")
        ),
        "final_val_az_accuracy": final.get(
            "val_az_accuracy", nested_scalar(summary, "final", "ood_val", "az_accuracy")
        ),
        "final_val_objective": final.get("val_objective", ""),
        "final_codebook_max_abs_drift": final.get(
            "codebook_max_abs_drift", nested_scalar(summary, "codebook_max_abs_drift")
        ),
        "final_plus_max_abs_drift": final.get(
            "plus_max_abs_drift", nested_scalar(summary, "plus_max_abs_drift")
        ),
        "baseline_ood_val_au_accuracy": nested_scalar(
            summary, "baseline", "ood_val", "au_accuracy"
        ),
        "baseline_ood_test_au_accuracy": nested_scalar(
            summary, "baseline", "ood_test", "au_accuracy"
        ),
        "baseline_ood_test_az_accuracy": nested_scalar(
            summary, "baseline", "ood_test", "az_accuracy"
        ),
        "baseline_seen_test_au_accuracy": nested_scalar(
            summary, "baseline", "seen_test", "au_accuracy"
        ),
        "final_ood_test_au_accuracy": nested_scalar(
            summary, "final", "ood_test", "au_accuracy"
        ),
        "final_ood_test_az_accuracy": nested_scalar(
            summary, "final", "ood_test", "az_accuracy"
        ),
        "final_seen_test_au_accuracy": nested_scalar(
            summary, "final", "seen_test", "au_accuracy"
        ),
        "delta_ood_test_au": nested_scalar(summary, "delta_ood_test_au"),
        "delta_ood_test_az": nested_scalar(summary, "delta_ood_test_az"),
        "seen_retention_delta_au": nested_scalar(summary, "seen_retention_delta_au"),
        "summary_best_label_free_val_objective": nested_scalar(
            summary, "best_label_free_val_objective"
        ),
        "summary_codebook_max_abs_drift": nested_scalar(
            summary, "codebook_max_abs_drift"
        ),
        "summary_plus_max_abs_drift": nested_scalar(summary, "plus_max_abs_drift"),
    }


def copy_key_run_files(run_dir: Path) -> None:
    if run_dir.name not in KEY_RUN_NOTES:
        return
    dest = KEY_RUNS_DIR / run_dir.name
    dest.mkdir(parents=True, exist_ok=True)
    for filename in ["config.yaml", "metrics.csv", "baseline.json", "adaptation_summary.json"]:
        src = run_dir / filename
        if src.exists():
            shutil.copy2(src, dest / filename)


def main() -> None:
    RECORDS_DIR.mkdir(parents=True, exist_ok=True)
    KEY_RUNS_DIR.mkdir(parents=True, exist_ok=True)
    run_dirs = sorted(path for path in RUNS_DIR.iterdir() if path.is_dir()) if RUNS_DIR.exists() else []
    ledger_text = formal_ledger_text()
    rows = [row_for_run(run_dir, ledger_text) for run_dir in run_dirs]
    for run_dir in run_dirs:
        copy_key_run_files(run_dir)
    with MANIFEST_PATH.open("w", newline="", encoding="utf-8") as f:
        writer = csv.DictWriter(f, fieldnames=FIELDS, lineterminator="\n")
        writer.writeheader()
        writer.writerows(rows)
    key_count = sum(1 for row in rows if row["is_key_run"] == "yes")
    formal_count = sum(1 for row in rows if row["run_class"] == "formal")
    adaptation_count = sum(1 for row in rows if row["run_type"] == "adaptation")
    print(
        f"Wrote {MANIFEST_PATH.relative_to(ROOT)} with {len(rows)} runs "
        f"({formal_count} formal, {adaptation_count} adaptation, {key_count} key)."
    )
    print(f"Copied key run config/metrics under {KEY_RUNS_DIR.relative_to(ROOT)}.")


if __name__ == "__main__":
    main()
