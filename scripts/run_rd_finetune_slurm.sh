#!/usr/bin/env bash
set -euo pipefail
[[ $# == 3 && -n "${SLURM_JOB_ID:-}" ]] || exit 2
CONFIG=$1
RUN=$2
TASK=$3
ROOT=$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)
source "$HOME/miniconda3/etc/profile.d/conda.sh"
conda activate xuanjie
cd "$ROOT"
export OMP_NUM_THREADS=${SLURM_CPUS_PER_TASK:-4}
export MKL_NUM_THREADS=${SLURM_CPUS_PER_TASK:-4}
mkdir -p "runs/$RUN/reproducibility"
cp "$CONFIG" "runs/$RUN/reproducibility/submitted_config.yaml"
git rev-parse HEAD > "runs/$RUN/reproducibility/git_head.txt"
git diff --binary HEAD > "runs/$RUN/reproducibility/tracked_changes.patch"
git ls-files -co --exclude-standard -z -- '*.py' '*.yaml' '*.sh' '*.json' | sort -zu \
  > "runs/$RUN/reproducibility/source_files.list0"
tar -czf "runs/$RUN/reproducibility/source.tar.gz" --null -T "runs/$RUN/reproducibility/source_files.list0"
case "$TASK" in
  newstyle)
    python -u -m src.finetune_v3 --config "$CONFIG" --run_name "$RUN" 2>&1 | tee "runs/$RUN/train.log"
    ;;
  newcontent|content_style)
    python -u -m src.finetune_content --config "$CONFIG" --prepare 2>&1 | tee "runs/$RUN/prepare.log"
    python -u -m src.finetune_content --config "$CONFIG" --run_name "$RUN" 2>&1 | tee "runs/$RUN/train.log"
    ;;
  *) exit 2 ;;
esac
