#!/usr/bin/env bash
set -euo pipefail

PROJECT_ROOT=$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)
cd "${PROJECT_ROOT}"

STAMP=${AOST_STAMP:-$(date +%Y%m%d-%H%M)}
GPU_RESOURCE=${AOST_GPU_RESOURCE:-gpu:nvidia-rtx-5000-ada-generation:1}
SBATCH_COMMON=(
  -p ws-ia
  -N 1
  --gres="${GPU_RESOURCE}"
  --mem=32G
  -c 4
  --time=24:00:00
)

TEACHER_RUN="${STAMP}__aost_c128_k26_hungarian_oracle_teacher_h2048x3_s0"
MATCHED_RUN="${STAMP}__aost_teacherA_v3w100_ce001_s0_10k"
ORACLE_RUN="${STAMP}__aost_oracle_v3w100_ce001_s0_10k"
WEAK_RUN="${STAMP}__aost_oracle_v3w100_ce0001_s0_10k"

for run_name in "${TEACHER_RUN}" "${MATCHED_RUN}" "${ORACLE_RUN}" "${WEAK_RUN}"; do
  mkdir -p "runs/${run_name}"
done

TEACHER_JOB=$(sbatch --parsable "${SBATCH_COMMON[@]}" \
  --job-name=aost-oracle-teacher \
  --output="runs/${TEACHER_RUN}/slurm-%j.out" \
  --wrap="bash scripts/run_train_slurm.sh configs/aost_c128_k26_hungarian_oracle_teacher_h2048x3.yaml ${TEACHER_RUN}")

DEPENDENCY="afterok:${TEACHER_JOB}"
ORACLE_CHECKPOINT="runs/${TEACHER_RUN}/latest.pt"

MATCHED_JOB=$(sbatch --parsable "${SBATCH_COMMON[@]}" \
  --dependency="${DEPENDENCY}" \
  --job-name=aost-teacherA-joint \
  --output="runs/${MATCHED_RUN}/slurm-%j.out" \
  --wrap="bash scripts/run_train_slurm.sh configs/aost_teacherA_v3w100_ce001_c128_s0_10k.yaml ${MATCHED_RUN}")

ORACLE_JOB=$(sbatch --parsable "${SBATCH_COMMON[@]}" \
  --dependency="${DEPENDENCY}" \
  --job-name=aost-oracle-joint \
  --output="runs/${ORACLE_RUN}/slurm-%j.out" \
  --wrap="bash scripts/run_train_slurm.sh configs/aost_oracle_v3w100_ce001_c128_s0_10k.yaml ${ORACLE_RUN} --addition_init_checkpoint ${ORACLE_CHECKPOINT}")

WEAK_JOB=$(sbatch --parsable "${SBATCH_COMMON[@]}" \
  --dependency="${DEPENDENCY}" \
  --job-name=aost-oracle-weak \
  --output="runs/${WEAK_RUN}/slurm-%j.out" \
  --wrap="bash scripts/run_train_slurm.sh configs/aost_oracle_v3w100_ce0001_c128_s0_10k.yaml ${WEAK_RUN} --addition_init_checkpoint ${ORACLE_CHECKPOINT}")

printf 'teacher_job=%s run=%s\n' "${TEACHER_JOB}" "${TEACHER_RUN}"
printf 'matched_job=%s run=%s dependency=%s\n' "${MATCHED_JOB}" "${MATCHED_RUN}" "${DEPENDENCY}"
printf 'oracle_job=%s run=%s dependency=%s\n' "${ORACLE_JOB}" "${ORACLE_RUN}" "${DEPENDENCY}"
printf 'weak_job=%s run=%s dependency=%s\n' "${WEAK_JOB}" "${WEAK_RUN}" "${DEPENDENCY}"
