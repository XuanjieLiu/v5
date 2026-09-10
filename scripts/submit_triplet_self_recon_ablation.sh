#!/usr/bin/env bash
set -euo pipefail

PROJECT_ROOT=$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)
cd "${PROJECT_ROOT}"

STAMP=${TRIPLET_RECON_STAMP:-$(date +%Y%m%d-%H%M)}
GPU_RESOURCE=${GPU_RESOURCE:-gpu:nvidia-rtx-5000-ada-generation:1}
SBATCH_COMMON=(
  -p ws-ia
  -N 1
  --gres="${GPU_RESOURCE}"
  --mem=32G
  -c 4
  --time=24:00:00
)

AGUSA_NO_RECON_RUN="${STAMP}__agusa_bifoa_v3w30_addw001_frozencb_norecon_lossdiag_s0_10k"
AGUSA_RECON_RUN="${STAMP}__agusa_bifoa_v3w30_addw001_frozencb_tripletrecon_r1_lossdiag_s0_10k"
AOST_NO_RECON_RUN="${STAMP}__aost_oracle_v3w100_ce001_frozencb_norecon_eval16_lossdiag_s0_10k"
AOST_RECON_RUN="${STAMP}__aost_oracle_v3w100_ce001_frozencb_tripletrecon_r1_eval16_lossdiag_s0_10k"

submit() {
  local job_name=$1
  local config=$2
  local run_name=$3
  mkdir -p "runs/${run_name}"
  sbatch --parsable "${SBATCH_COMMON[@]}" \
    --job-name="${job_name}" \
    --output="runs/${run_name}/slurm-%j.out" \
    --wrap="bash scripts/run_${4}_slurm.sh ${config} ${run_name}"
}

AGUSA_NO_RECON_JOB=$(submit \
  agusa-no-recon \
  configs/agusa_srj_bifoa_v3w30_addw001_frozencb_triplet_norecon_c128.yaml \
  "${AGUSA_NO_RECON_RUN}" \
  adapt)
AGUSA_RECON_JOB=$(submit \
  agusa-triplet-recon \
  configs/agusa_srj_bifoa_v3w30_addw001_frozencb_triplet_selfrecon_r1_c128.yaml \
  "${AGUSA_RECON_RUN}" \
  adapt)
AOST_NO_RECON_JOB=$(submit \
  aost-no-recon \
  configs/aost_oracle_v3w100_ce001_frozencb_triplet_norecon_c128_s0_10k.yaml \
  "${AOST_NO_RECON_RUN}" \
  train)
AOST_RECON_JOB=$(submit \
  aost-triplet-recon \
  configs/aost_oracle_v3w100_ce001_frozencb_triplet_selfrecon_r1_c128_s0_10k.yaml \
  "${AOST_RECON_RUN}" \
  train)

printf 'agusa_no_recon_job=%s run=%s\n' "${AGUSA_NO_RECON_JOB}" "${AGUSA_NO_RECON_RUN}"
printf 'agusa_recon_job=%s run=%s\n' "${AGUSA_RECON_JOB}" "${AGUSA_RECON_RUN}"
printf 'aost_no_recon_job=%s run=%s\n' "${AOST_NO_RECON_JOB}" "${AOST_NO_RECON_RUN}"
printf 'aost_recon_job=%s run=%s\n' "${AOST_RECON_JOB}" "${AOST_RECON_RUN}"
