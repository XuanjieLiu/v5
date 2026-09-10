#!/usr/bin/env bash
set -euo pipefail

PROJECT_ROOT=$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)
cd "${PROJECT_ROOT}"

STAMP=${AOST_EVAL16_STAMP:-$(date +%Y%m%d-%H%M)}
GPU_RESOURCE=${GPU_RESOURCE:-gpu:nvidia-rtx-5000-ada-generation:1}
SBATCH_COMMON=(
  -p ws-ia
  -N 1
  --gres="${GPU_RESOURCE}"
  --mem=32G
  -c 4
  --time=24:00:00
)

NO_RECON_RUN="${STAMP}__aost_oracle_v3w100_ce001_frozencb_norecon_eval16_s0_10k"
RECON_RUN="${STAMP}__aost_oracle_v3w100_ce001_frozencb_tripletrecon_r1_eval16_s0_10k"

submit() {
  local job_name=$1
  local config=$2
  local run_name=$3
  mkdir -p "runs/${run_name}"
  sbatch --parsable "${SBATCH_COMMON[@]}" \
    --job-name="${job_name}" \
    --output="runs/${run_name}/slurm-%j.out" \
    --wrap="bash scripts/run_train_slurm.sh ${config} ${run_name}"
}

NO_RECON_JOB=$(submit \
  aost-no-recon-eval16 \
  configs/aost_oracle_v3w100_ce001_frozencb_triplet_norecon_c128_s0_10k.yaml \
  "${NO_RECON_RUN}")
RECON_JOB=$(submit \
  aost-triplet-recon-eval16 \
  configs/aost_oracle_v3w100_ce001_frozencb_triplet_selfrecon_r1_c128_s0_10k.yaml \
  "${RECON_RUN}")

printf 'aost_no_recon_job=%s run=%s\n' "${NO_RECON_JOB}" "${NO_RECON_RUN}"
printf 'aost_recon_job=%s run=%s\n' "${RECON_JOB}" "${RECON_RUN}"
