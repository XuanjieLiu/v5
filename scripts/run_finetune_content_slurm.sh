#!/usr/bin/env bash
set -euo pipefail
if [[ $# -lt 2 ]]; then
  echo "Usage: $0 CONFIG RUN_NAME [ARGS ...]" >&2
  exit 2
fi
CONFIG_PATH=$1
RUN_NAME=$2
shift 2
PROJECT_ROOT=$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)
source "${HOME}/miniconda3/etc/profile.d/conda.sh"
conda activate xuanjie
cd "${PROJECT_ROOT}"
export OMP_NUM_THREADS=${SLURM_CPUS_PER_TASK:-4}
mkdir -p "runs/${RUN_NAME}"
python -u -m src.finetune_content --config "${CONFIG_PATH}" --run_name "${RUN_NAME}" \
  "$@" 2>&1 | tee "runs/${RUN_NAME}/train.log"
