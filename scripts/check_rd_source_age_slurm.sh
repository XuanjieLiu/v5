#!/usr/bin/env bash
set -euo pipefail
[[ -n "${SLURM_JOB_ID:-}" ]] || exit 2
export OMP_NUM_THREADS=${SLURM_CPUS_PER_TASK:-4}
export MKL_NUM_THREADS=${SLURM_CPUS_PER_TASK:-4}
VVI=/home/xuanjie.liu/Projects/variance-versus-invariance
V5=/home/xuanjie.liu/Projects/v5
PY=/home/xuanjie.liu/.venvs/v3_audio/bin/python
cd "$VVI"
"$PY" -m unittest discover -s tests -p test_checkpoint_schedule.py
"$PY" -m unittest discover -s tests -p test_representation_distillation.py
"$PY" -m unittest discover -s tests -p test_style_bypass.py
"$PY" -m py_compile trainer.py utils/checkpoint_schedule.py scripts/accept_rd_v3.py
"$PY" scripts/accept_rd_v3.py --output logs/rd_hex_acceptance_20261121 \
  logs/20261120-0935__VVI-IBI-RD-HEX-RANK2-LR1E4-S0 \
  logs/20261120-0935__VVI-IBI-RD-HEX-RANK2-LR3E4-S0
source "$HOME/miniconda3/etc/profile.d/conda.sh"
conda activate xuanjie
cd "$V5"
python -m unittest discover -s tests -p test_rd_transfer_campaign.py
python -m unittest discover -s tests -p test_v3_finetuning.py
python -m py_compile scripts/check_rd_transfer.py scripts/run_rd_source_campaign.py
python scripts/run_rd_source_campaign.py --manifest configs/ibi/rd_source_age_campaign.json --validate-only
python scripts/check_rd_transfer.py
echo RD_SOURCE_AGE_PREFLIGHT_COMPLETE
