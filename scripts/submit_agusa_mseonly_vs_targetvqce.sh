#!/usr/bin/env bash
set -euo pipefail

PROJECT_ROOT=$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)
cd "${PROJECT_ROOT}"

STAMP=${AGUSA_PREDLOSS_STAMP:-$(date +%Y%m%d-%H%M)}
GPU_RESOURCE=${GPU_RESOURCE:-gpu:nvidia-rtx-5000-ada-generation:1}
SBATCH_COMMON=(
  -p ws-ia
  -N 1
  --gres="${GPU_RESOURCE}"
  --mem=32G
  -c 4
  --time=24:00:00
)

MSE_ONLY_RUN="${STAMP}__agusa_bifoa_v3w30_addw001_frozencb_tripletrecon_r1_mseonly_s0_10k"
TARGET_VQ_CE_RUN="${STAMP}__agusa_pred_targetvqce_v3w30_ce001_frozencb_tripletrecon_r1_s0_10k"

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

MSE_ONLY_JOB=$(submit \
  agusa-mse-only \
  configs/agusa_bifoa_v3w30_addw001_frozencb_tripletrecon_r1_mseonly_c128.yaml \
  "${MSE_ONLY_RUN}")
TARGET_VQ_CE_JOB=$(submit \
  agusa-target-vq-ce \
  configs/agusa_pred_targetvqce_v3w30_ce001_frozencb_tripletrecon_r1_c128.yaml \
  "${TARGET_VQ_CE_RUN}")

printf 'mse_only_job=%s run=%s\n' "${MSE_ONLY_JOB}" "${MSE_ONLY_RUN}"
printf 'target_vq_ce_job=%s run=%s\n' "${TARGET_VQ_CE_JOB}" "${TARGET_VQ_CE_RUN}"
