# V5 operation manual

This directory records how to run the first V5 uppercase multi-style addition experiment.

Config documentation lives in [CONFIG_REFERENCE.md](CONFIG_REFERENCE.md). Every
code change that adds, removes, renames, or changes the meaning of a config key
must update that reference in the same change.

## Resource rule

Do not run training or heavy recomputation on the login node. Start training through a
SLURM GPU job step. On this cluster, use `salloc` plus `srun`; a plain
`salloc ... bash -lc` shell can allocate a GPU node while still leaving CUDA
invisible inside Python.

```bash
salloc -p ws-ia -N 1 --gres=gpu:nvidia-rtx-5000-ada-generation:1 --mem=32G srun bash -lc '
  set -euo pipefail
  source ~/miniconda3/etc/profile.d/conda.sh
  conda activate xuanjie
  cd /home/xuanjie.liu/Projects/v5

  python - <<'"'"'PY'"'"'
import torch
print("cuda_available", torch.cuda.is_available())
if torch.cuda.is_available():
    print("cuda_device", torch.cuda.get_device_name(0))
else:
    raise SystemExit("No CUDA visible; aborting.")
PY

  python -m src.train --config configs/label_free_direct_vq_plus_mse_ste.yaml
'
```

## Experiment

Goal: train label-free content-space addition on V3 uppercase representations. Most baselines freeze V3; SSJ-VQ+ jointly trains V3 on same-style page samples while synchronizing addition triples within each page.

Defaults:

- V3 checkpoint: `../variance-versus-invariance/logs/uppercase_letters_run2_batch32_resume/cp_epoch304.pt`
- Number mapping: `0=A, 1=B, ..., 20=U`
- Ordered triplets: `(a,b,c)` where `a+b=c` and `0<=a,b,c<=20`
- Split: fixed 30% train / 70% eval by ordered triplet
- Train images: `../data/UppercaseLetters/train`
- Eval images: `../data/UppercaseLetters/test`

Self-supervised boundary:

- The training loss may use only observed perceptual images, same-style V3 page samples, and V3 content/VQ representations from those observations.
- Numeric/letter ids are allowed for constructing the synthetic perceptual triplet stream and for diagnostics.
- Numeric/letter ids must not define the loss target, a canonical target code, or extra same-class positives.
- `number_accuracy`, heatmaps, confusion plots, and V3 code-to-letter mappings are labelled probes, not training signals.

Main label-free config families:

- `configs/label_free_pca_d2_mse_ste.yaml`
- `configs/label_free_pca_d4_mse_ste.yaml`
- `configs/label_free_pca_d8_mse_ste.yaml`
- `configs/label_free_learned_d2_recon_mse_ste.yaml`
- `configs/label_free_learned_d4_recon_mse_ste.yaml`
- `configs/label_free_learned_d8_recon_mse_ste.yaml`
- `configs/label_free_vq_ce_hard.yaml`
- `configs/label_free_vq_ce_soft.yaml`
- `configs/ssj_vq_plus_h4096x4_lr3e4_msel1_100k.yaml`

Config switches:

- `operation_space: identity|pca|learned` selects the content space used by the plus net.
- `operation_dim: 2|4|8|...` sets the PCA or learned bottleneck dimension.
- `projector_recon_loss_weight` anchors a learned projector with an autoencoder reconstruction loss.
- `prediction_mode: content|code_logits` selects MSE+STE content prediction or direct VQ-code logits.
- `target_vq_ce_loss_weight` enables CE against the V3 VQ index of the observed target image `x_c`.
- `target_vq_ce_mode: hard|soft` selects exact target-index CE or codebook-distance soft CE.
- `train_input_mode: v3_page_sync` enables SSJ-VQ+ same-style page training for joint V3 runs.
- `plus_hidden_dim`, `plus_hidden_layers`, `learning_rate`, and `max_steps` are the first knobs for bigger-net, LR, and longer overfit sweeps.
- `vis_sample_seed` controls reproducible random sampling for `triplet_grid_step_<N>.png`; if omitted, `seed` is used.
- `triplet_grid_keep_last` controls how many `triplet_grid_step_<N>.png` files to keep per run; default is `3`, and `0` means keep all.

## Current Joint Framework

The current joint V3 plus addition framework is named **Style-Synchronous Joint VQ-Plus**,
abbreviated **SSJ-VQ+**.

- Style-Synchronous: each train sample is a same-style V3 page with content-varying fragments.
- Joint: the same page batch trains V3 and the plus-net in one backward pass.
- VQ-Plus: plus-net output is snapped through the V3 content VQ codebook with STE.

The paper-style architecture figure is stored at:

![Style-Synchronous Joint VQ-Plus architecture](figures/style_synchronous_joint_vq_plus.png)

Markdown model diagram:

```mermaid
flowchart TD
    Loader["V3 page loader"] --> Page["same-style page batch: [B, 26, C, H, W]"]
    Page --> V3Enc["trainable V3 encoder"]
    V3Enc --> VQ["trainable content VQ"]
    V3Enc --> Style["style codes"]
    VQ --> AllCodes["content VQ for all fragments"]
    AllCodes --> V3Dec["V3 decoder"]
    Style --> V3Dec
    V3Dec --> V3Loss["full original V3 loss"]

    Page --> Labels["content labels for gather only"]
    Labels --> Gather["sample valid (a,b,c) within same page"]
    AllCodes --> Gather
    Gather --> CA["c_a"]
    Gather --> CB["c_b"]
    Gather --> CC["stopgrad c_c"]
    CA --> Plus["ContentPlusNet"]
    CB --> Plus
    Plus --> Raw["pred_raw"]
    Raw --> PredVQ["nearest V3 VQ + STE"]
    PredVQ --> Pred["pred_vq"]
    Pred --> AddLoss["L_add = MSE + L1(pred_vq, stopgrad c_c) + commit"]
    CC --> AddLoss

    V3Loss --> Total["total loss"]
    AddLoss --> Total
    Total --> Update["AdamW updates plus-net LR and V3 LR param groups"]
```

Current stabilized SSJ-VQ+ config:

- `configs/ssj_vq_plus_h4096x4_lr3e4_msel1_staged_predvq.yaml`
- `train_input_mode: v3_page_sync`
- `use_symmetry: false`
- `plus_hidden_dim: 4096`
- `plus_hidden_layers: 4`
- `learning_rate: 0.0003`
- `v3_learning_rate: 0.000003`
- `v3_loss_weight: 30.0`
- `addition_triplets_per_page: 8`
- `pred_freeze_codebook: false`
- `pred_codebook_update_start_step: 10000`
- `pred_codebook_update_interval: 10`
- `pred_codebook_ema_update_weight: 0.02`
- `pred_codebook_max_l2_from_init: 10.0`

Notes:

- Joint V3 training must use `v3_page_sync`; random-style triplet batches violate the V3 sample assumption.
- Addition triples are gathered from within each same-style page, not loaded as independent random-style fragments.
- Labels, numbers, letters, and style names are allowed for construction and diagnostics only; they are not loss targets.

## Run Naming

Use this run-name format for new experiments:

```text
YYYYMMDD-HHMM__experiment_slug
```

Examples:

```text
20260623-0642__dvq_ratio01_h4096x4_c01
20260623-0715__hard_ce_lr3e5_resume
```

Rationale:

- Lexicographic order is chronological order.
- The minute-level timestamp avoids same-day collisions.
- `-` and `_` are easy to handle in shell scripts.
- Keep the slug short but include the method and the most important hyperparameters.

## Reading The Visuals

- `train_addition_heatmap.png` contains only pairs present in the train split.
- `eval_addition_heatmap.png` contains only pairs present in the eval/test split.
- Blank heatmap cells are absent pairs, either because `a+b>20` or because that pair is not in the split.
- A colored heatmap cell is the per-pair diagnostic number accuracy.
- With the current deterministic eval, each pair is evaluated once, so colored cells are usually `0` or `1`. Intermediate values require repeated eval samples per pair.
- `number_accuracy` maps a predicted VQ atom through a labelled code-to-number diagnostic probe before comparison.
- `code_accuracy` requires exact equality between the predicted VQ atom id and the observed target image's VQ atom id.
- `triplet_grid_step_<N>.png` samples random eval/test triplets, not train triplets.

## Commands

Use timestamp-first run names:

```bash
RUN_NAME="$(date +%Y%m%d-%H%M)__short_experiment_slug"
```

Launch a full run:

```bash
RUN_NAME="$(date +%Y%m%d-%H%M)__dvq_ratio1_h4096_c01_lr1e3"

salloc -p ws-ia -N 1 --gres=gpu:nvidia-rtx-5000-ada-generation:1 --mem=32G srun bash -lc '
  set -euo pipefail
  source ~/miniconda3/etc/profile.d/conda.sh
  conda activate xuanjie
  cd /home/xuanjie.liu/Projects/v5

  python - <<'"'"'PY'"'"'
import torch
print("cuda_available", torch.cuda.is_available())
if torch.cuda.is_available():
    print("cuda_device", torch.cuda.get_device_name(0))
else:
    raise SystemExit("No CUDA visible; aborting.")
PY

  python -m src.train \
    --config configs/label_free_direct_vq_plus_mse_ste.yaml \
    --max_steps 5000 \
    --device cuda \
    --run_name '"$RUN_NAME"' \
    2>&1 | tee runs/'"$RUN_NAME"'/train.log
'
```

Common overrides:

```bash
--batch_size 64
--eval_interval 200
--learning_rate 0.0001
--plus_hidden_dim 4096
--plus_hidden_layers 4
--train_ratio 1.0
--triplet_split_mode all
--pred_commit_loss_weight 0.1
```

Short GPU smoke:

```bash
RUN_NAME="$(date +%Y%m%d-%H%M)__smoke_dvq"

salloc -p ws-ia -N 1 --gres=gpu:nvidia-rtx-5000-ada-generation:1 --mem=32G srun bash -lc '
  set -euo pipefail
  source ~/miniconda3/etc/profile.d/conda.sh
  conda activate xuanjie
  cd /home/xuanjie.liu/Projects/v5

  python -m src.train \
    --config configs/label_free_direct_vq_plus_mse_ste.yaml \
    --run_name '"$RUN_NAME"' \
    --max_steps 5 \
    --eval_interval 5 \
    --batch_size 4 \
    --device cuda
'
```

Resume an interrupted run:

```bash
RUN_NAME="20260628-1200__ssj_vq_plus_h4096x4_lr3e4_msel1_100k"

salloc -p ws-ia -N 1 --gres=gpu:nvidia-rtx-5000-ada-generation:1 --mem=32G srun bash -lc '
  set -euo pipefail
  source ~/miniconda3/etc/profile.d/conda.sh
  conda activate xuanjie
  cd /home/xuanjie.liu/Projects/v5

  python -m src.train \
    --config configs/ssj_vq_plus_h4096x4_lr3e4_msel1_100k.yaml \
    --max_steps 100000 \
    --device cuda \
    --run_name '"$RUN_NAME"' \
    --resume_checkpoint runs/'"$RUN_NAME"'/latest.pt \
    --resume_optimizer \
    2>&1 | tee -a runs/'"$RUN_NAME"'/train.log
'
```

## Outputs

Each run writes to:

```text
v5/runs/<run_name>/
```

Key files:

- `config.yaml`
- `split.json`
- `number_letter_map.json`
- `v3_codebook_mapping.json`
- `metrics.csv`
- `metrics.jsonl`
- `latest.pt`
- `best_1.pt`
- `vis/metrics.png`
- `vis/v3_diagnostics.png`
- `vis/train_addition_heatmap.png`
- `vis/eval_addition_heatmap.png`
- `vis/eval_confusion.png`
- `vis/triplet_grid_step_<N>.png`

## Notes

The V3 codebook atom id is not assumed to match the letter id. The run estimates an atom-to-letter majority mapping from uppercase train pages and saves it in `v3_codebook_mapping.json`.

## Artifact Policy

- Do not commit `runs/` or checkpoint files.
- Checkpoints are local artifacts and are ignored by git.
- Preserve lightweight experiment evidence in `experiment_records/` and in the experiment report files.
- Generate/update the lightweight run manifest before deleting local run artifacts:

```bash
python scripts/collect_run_manifest.py
```

- Preview cleanup first, then apply it:

```bash
python scripts/clean_runs.py
python scripts/clean_runs.py --apply
```
