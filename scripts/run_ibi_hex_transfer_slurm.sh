#!/usr/bin/env bash
# Use with sbatch --chdir=/home/xuanjie.liu/Projects/v5 --wrap="bash scripts/..."
set -euo pipefail
[[ -n "${SLURM_JOB_ID:-}" && $(hostname) != lo-* ]] || exit 2
source_name=$1
setting=$2
case "$source_name/$setting" in
  v3/complement|v3/full128|b/full|e/full|b/checkerboard|e/checkerboard) ;;
  *) echo 'Unexpected HexDigits condition' >&2; exit 2 ;;
esac
stem="ibi_p0_hex_${source_name}_${setting}_s0_10k"
cfg="configs/$stem.yaml"
run="20261223__$stem"
out="runs/$run"
[[ ! -e "$out" ]] || { echo "Refusing to overwrite $out" >&2; exit 1; }
mkdir "$out"
{
  date -Is
  hostname
  echo "$SLURM_JOB_ID"
  git rev-parse HEAD
  git -C ../variance-versus-invariance rev-parse HEAD
  sha256sum "$cfg"
} | tee "$out/launch.txt"
bash scripts/run_finetune_v3_slurm.sh "$cfg" "$run"
source "$HOME/miniconda3/etc/profile.d/conda.sh"
conda activate xuanjie
python -u -m scripts.ibi_hex_transfer_probes --config "$cfg" \
  --checkpoint "$out/latest.pt" --output "$out/transfer_probes_final.json"
python -u -m scripts.compare_ibi_hex_transfer "$out" --source "$source_name" --setting "$setting"
echo "Comparison saved for $run"
