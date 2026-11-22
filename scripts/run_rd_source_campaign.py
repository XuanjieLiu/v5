"""Run a VVI source job and submit matched FT jobs as atomic snapshots arrive.

This SLURM-only dispatcher does not import training modules, consume their RNG,
or change their optimizer. Its JSON receipt is the live downstream job ledger.
"""
import argparse
import hashlib
import json
import os
from pathlib import Path
import shlex
import signal
import subprocess
import time

import yaml

ROOT = Path(__file__).resolve().parents[1]
VVI = ROOT.parent / "variance-versus-invariance"
ALLOWED_DIFFERENCES = {"run_name", "v3_config", "v3_checkpoint", "expanded_checkpoint"}


def resolve(path):
    return (ROOT / path).resolve()


def validate_campaign(manifest):
    if len(set(manifest["ages"])) != 4 or any(type(e) is not int or e < 0 for e in manifest["ages"]):
        raise ValueError("Register exactly four distinct zero-based source ages")
    expected = {(e, task) for e in manifest["ages"] for task in ("newstyle", "newcontent", "content_style")}
    actual = {(a["epoch"], a["task"]) for a in manifest["arms"]}
    if actual != expected or len(manifest["arms"]) != len(expected):
        raise ValueError("Expected three unique tasks per source snapshot")
    source = yaml.safe_load(resolve(manifest["source_config"]).read_text())
    if source["snapshot_epochs"] != manifest["ages"] or source["epochs"] != max(manifest["ages"]) + 1:
        raise ValueError("Source budget/snapshots differ from the campaign")
    hashes = {}
    expansions = set()
    for arm in manifest["arms"]:
        path = resolve(arm["config"])
        config = yaml.safe_load(path.read_text())
        reference = yaml.safe_load(resolve(arm["reference_config"]).read_text())
        differences = {k for k in config.keys() | reference.keys() if config.get(k) != reference.get(k)}
        if differences - ALLOWED_DIFFERENCES:
            raise ValueError(f"Unmatched FT protocol: {differences - ALLOWED_DIFFERENCES}")
        directory = resolve(manifest["source_checkpoint_dir"])
        if resolve(config["v3_checkpoint"]) != directory / f"cp_snapshot_epoch{arm['epoch']}.pt":
            raise ValueError("Wrong source snapshot")
        if resolve(config["v3_config"]) != directory / "config.yaml" or config["run_name"] != arm["run_name"]:
            raise ValueError("Wrong source config/run name")
        if arm["task"] != "newstyle":
            expanded = resolve(config["expanded_checkpoint"])
            if expanded in expansions or expanded == resolve(reference["expanded_checkpoint"]):
                raise ValueError("Never reuse another source/domain's expanded atoms")
            expansions.add(expanded)
        hashes[arm["config"]] = hashlib.sha256(path.read_bytes()).hexdigest()
    hashes[manifest["source_config"]] = hashlib.sha256(resolve(manifest["source_config"]).read_bytes()).hexdigest()
    return hashes


def ready_arms(manifest, submitted):
    directory = resolve(manifest["source_checkpoint_dir"])
    return [a for a in manifest["arms"] if a["run_name"] not in submitted
            and (directory / f"cp_snapshot_epoch{a['epoch']}.pt").is_file()]


def submit_arm(arm):
    run = ROOT / "runs" / arm["run_name"]
    run.mkdir(parents=True, exist_ok=True)
    command = shlex.join(["bash", str(ROOT / "scripts/run_rd_finetune_slurm.sh"),
                         str(resolve(arm["config"])), arm["run_name"], arm["task"]])
    result = subprocess.check_output([
        "sbatch", "--parsable", "--partition=ws-ia", "--nodes=1", "--gres=gpu:1",
        "--mem=32G", "--cpus-per-task=4", "--time=24:00:00", "--chdir=" + str(ROOT),
        "--job-name=" + arm["run_name"], "--output=" + str(run / "slurm.log"),
        "--wrap=" + command], text=True).strip()
    job = result.split(";")[0]
    if not job.isdigit():
        raise RuntimeError(f"Unexpected sbatch result: {result}")
    return job


def write_receipt(path, receipt):
    temp = path.with_suffix(".tmp")
    temp.write_text(json.dumps(receipt, indent=2) + "\n")
    temp.replace(path)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--manifest", type=Path, required=True)
    parser.add_argument("--validate-only", action="store_true")
    parser.add_argument("source_args", nargs=argparse.REMAINDER)
    args = parser.parse_args()
    if not os.environ.get("SLURM_JOB_ID"):
        raise RuntimeError("Run inside SLURM, never on the login node")
    manifest = json.loads(args.manifest.read_text())
    hashes = validate_campaign(manifest)
    if args.validate_only:
        print("CAMPAIGN_MATCH_PASS", len(manifest["arms"]), flush=True)
        return
    source_args = args.source_args[1:] if args.source_args[:1] == ["--"] else args.source_args
    expected = {"--config": str(resolve(manifest["source_config"])), "--name": manifest["source_run"]}
    supplied = dict(zip(source_args[::2], source_args[1::2]))
    if supplied.get("--name") != expected["--name"] or str(Path(supplied["--config"]).resolve()) != expected["--config"]:
        raise ValueError("Source launch arguments differ from registered campaign")
    if (resolve(manifest["source_checkpoint_dir"]) / "config.yaml").exists():
        raise FileExistsError("Source directory already contains a trained/started model")
    output = resolve(manifest["output_dir"])
    output.mkdir(parents=True, exist_ok=True)
    path = output / "submitted_jobs.json"
    if path.exists():
        raise FileExistsError("This campaign has already started; do not duplicate submissions")
    receipt = dict(manifest=manifest, config_sha256=hashes, source_job=os.environ["SLURM_JOB_ID"],
                   status="source_running", jobs={})
    write_receipt(path, receipt)
    process = subprocess.Popen(["bash", str(VVI / "slurm/train.sbatch"), *source_args],
                               cwd=VVI, start_new_session=True)
    def interrupted(signum, frame):
        raise InterruptedError(f"Dispatcher received signal {signum}")
    signal.signal(signal.SIGTERM, interrupted)
    signal.signal(signal.SIGINT, interrupted)
    try:
        while True:
            for arm in ready_arms(manifest, receipt["jobs"]):
                if validate_campaign(manifest) != hashes:
                    raise RuntimeError("Campaign configs changed during source training")
                job = submit_arm(arm)
                receipt["jobs"][arm["run_name"]] = {**arm, "job_id": job, "submitted_at_unix": time.time()}
                write_receipt(path, receipt)
                print("FT_SUBMITTED", job, arm["run_name"], flush=True)
            code = process.poll()
            if code is not None:
                if code != 0:
                    raise RuntimeError(f"Source training exited {code}")
                # Check once more: the final atomic save may race the preceding scan.
                if ready_arms(manifest, receipt["jobs"]):
                    continue
                if len(receipt["jobs"]) != len(manifest["arms"]):
                    raise RuntimeError("Source finished without all registered snapshots")
                break
            time.sleep(5)
        receipt["status"] = "source_complete_all_ft_submitted"
    except BaseException as error:
        receipt.update(status="dispatcher_failed", error=str(error))
        raise
    finally:
        if process.poll() is None:
            os.killpg(process.pid, signal.SIGTERM)
            try:
                process.wait(timeout=30)
            except subprocess.TimeoutExpired:
                os.killpg(process.pid, signal.SIGKILL)
                process.wait()
        write_receipt(path, receipt)


if __name__ == "__main__":
    main()
