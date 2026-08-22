#!/usr/bin/env bash
set -euo pipefail

PROJECT_ROOT=$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)
cd "${PROJECT_ROOT}"

STAMP=${MAPPING_RERUN_STAMP:-$(date +%Y%m%d-%H%M)}
GPU_RESOURCE=${V5_GPU_RESOURCE:-gpu:nvidia-rtx-5000-ada-generation:1}
SBATCH_COMMON=(
  -p ws-ia
  -N 1
  --gres="${GPU_RESOURCE}"
  --mem=32G
  -c 4
  --time=24:00:00
)

SRJ_W30_RUN="${STAMP}__agusa_srj_bifoa_v3w30_addw001_currentmap_s0_10k"
SRJ_W100_RUN="${STAMP}__agusa_srj_bifoa_v3w100_addw001_currentmap_s0_10k"
AOST_CE01_RUN="${STAMP}__aost_oracle_v3w100_ce01_currentmap_s0_30k"
AOST_CE1_RUN="${STAMP}__aost_oracle_v3w100_ce1_currentmap_s0_30k"

for run_name in \
  "${SRJ_W30_RUN}" \
  "${SRJ_W100_RUN}" \
  "${AOST_CE01_RUN}" \
  "${AOST_CE1_RUN}"; do
  mkdir -p "runs/${run_name}"
done

SRJ_W30_JOB=$(sbatch --parsable "${SBATCH_COMMON[@]}" \
  --job-name=agusa-srj-w30-map \
  --output="runs/${SRJ_W30_RUN}/slurm-%j.out" \
  --wrap="bash scripts/run_adapt_slurm.sh configs/agusa_srj_bifoa_fullv3_v3w30_addw001_c128.yaml ${SRJ_W30_RUN}")

SRJ_W100_JOB=$(sbatch --parsable "${SBATCH_COMMON[@]}" \
  --job-name=agusa-srj-w100-map \
  --output="runs/${SRJ_W100_RUN}/slurm-%j.out" \
  --wrap="bash scripts/run_adapt_slurm.sh configs/agusa_srj_bifoa_fullv3_v3w100_addw001_c128.yaml ${SRJ_W100_RUN}")

AOST_CE01_JOB=$(sbatch --parsable "${SBATCH_COMMON[@]}" \
  --job-name=aost-oracle-ce01 \
  --output="runs/${AOST_CE01_RUN}/slurm-%j.out" \
  --wrap="bash scripts/run_train_slurm.sh configs/aost_oracle_v3w100_ce01_c128_s0_30k.yaml ${AOST_CE01_RUN}")

AOST_CE1_JOB=$(sbatch --parsable "${SBATCH_COMMON[@]}" \
  --job-name=aost-oracle-ce1 \
  --output="runs/${AOST_CE1_RUN}/slurm-%j.out" \
  --wrap="bash scripts/run_train_slurm.sh configs/aost_oracle_v3w100_ce1_c128_s0_30k.yaml ${AOST_CE1_RUN}")

printf 'srj_w30_job=%s run=%s\n' "${SRJ_W30_JOB}" "${SRJ_W30_RUN}"
printf 'srj_w100_job=%s run=%s\n' "${SRJ_W100_JOB}" "${SRJ_W100_RUN}"
printf 'aost_ce01_job=%s run=%s\n' "${AOST_CE01_JOB}" "${AOST_CE01_RUN}"
printf 'aost_ce1_job=%s run=%s\n' "${AOST_CE1_JOB}" "${AOST_CE1_RUN}"
