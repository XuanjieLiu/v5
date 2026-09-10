#!/usr/bin/env bash
set -euo pipefail

PROJECT_ROOT=$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)
cd "${PROJECT_ROOT}"

STAMP=${AGUSA_RECON_R2_STAMP:-$(date +%Y%m%d-%H%M)}
GPU_RESOURCE=${GPU_RESOURCE:-gpu:nvidia-rtx-5000-ada-generation:1}
SBATCH_COMMON=(
  -p ws-ia
  -N 1
  --gres="${GPU_RESOURCE}"
  --mem=32G
  -c 4
  --time=24:00:00
)

BIFOA_RUN="${STAMP}__agusa_bifoa_v3w30_addw001_frozencb_tripletrecon_r2_s0_10k"
RECON_ONLY_RUN="${STAMP}__agusa_tripletrecon_only_v3w30_r2_frozencb_s0_10k"

submit() {
  local job_name=$1
  local config=$2
  local run_name=$3
  mkdir -p "runs/${run_name}"
  sbatch --parsable "${SBATCH_COMMON[@]}" \
    --job-name="${job_name}" \
    --output="runs/${run_name}/slurm-%j.out" \
    --wrap="bash scripts/run_adapt_slurm.sh ${config} ${run_name}"
}

BIFOA_JOB=$(submit \
  agusa-bifoa-recon-r2 \
  configs/agusa_srj_bifoa_v3w30_addw001_frozencb_triplet_selfrecon_r2_c128.yaml \
  "${BIFOA_RUN}")
RECON_ONLY_JOB=$(submit \
  agusa-recon-only-r2 \
  configs/agusa_srj_triplet_recon_only_v3w30_r2_frozencb_c128.yaml \
  "${RECON_ONLY_RUN}")

printf 'bifoa_job=%s run=%s\n' "${BIFOA_JOB}" "${BIFOA_RUN}"
printf 'recon_only_job=%s run=%s\n' "${RECON_ONLY_JOB}" "${RECON_ONLY_RUN}"
