#!/usr/bin/env bash
set -euo pipefail
ROOT=/home/xuanjie.liu/Projects/v5
exec /home/xuanjie.liu/.venvs/v3_audio/bin/python -u "$ROOT/scripts/run_rd_source_campaign.py" \
  --manifest "$ROOT/configs/ibi/rd_source_age_campaign.json" -- "$@"
