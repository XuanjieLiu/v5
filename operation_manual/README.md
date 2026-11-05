# V5 operation manual

This directory records operational procedures for V5 runs. Research conclusions
and next decisions live in [../EXPERIMENT_SUMMARY.md](../EXPERIMENT_SUMMARY.md)
and [../research/directions](../research/directions).

Config documentation lives in [CONFIG_REFERENCE.md](CONFIG_REFERENCE.md). Every
code change that adds, removes, renames, or changes the meaning of a config key
must update that reference in the same change.

Train/adapt data flow and loss composition are documented in
[PIPELINES.md](PIPELINES.md). Use `python -m src.pipelines.catalog` to expand a
specific config; every new run also records `pipeline.md` and `pipeline.json`.

Offline report generation, ZIP delivery, and backup policy are documented in
[REPORTS.md](REPORTS.md). Generated `reports/` contents are excluded from Git.

## Resource rule

Do not run project Python commands on the login node. This includes training,
smoke runs, evaluation, dataset generation, unit tests, and `py_compile`.
Use the login node only for editing files and submitting/querying SLURM jobs.
On this cluster, use `salloc` plus an inner `srun`; a plain
`salloc ... bash -lc` shell can allocate a GPU node while still executing its
command on the submission host or leaving CUDA invisible inside Python.

Every Python command shown later in this manual is intended to run inside such
an `srun` job step, even where the allocation wrapper is omitted for brevity.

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

Goal: train label-free content-space addition on V3 uppercase representations.
Most baselines freeze V3; SSJ-VQ+ uses one same-style page stream, while
SDJ-VQ+ combines the original page stream with independent mixed-style
seen-palette addition triplets.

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
- `number_accuracy`, LMCA, MLCCR, heatmaps, confusion plots, and V3
  code-to-letter mappings are labelled probes, not training signals. LMCA
  idealizes `a/b/c` as their current label-majority VQ atoms; MLCCR checks
  majority label/code round-trip health on balanced A-U and A-Z probes.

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
- `configs/vvi_rq13_k104_d4_native_probe.yaml`
- `configs/vvi_rq13_k104_d8_native_probe.yaml`
- `configs/agusa_c128_k26_hard_ce_teacher.yaml`
- `configs/agusa_c128_k26_nearest_vq_teacher.yaml`
- `configs/agusa_zero_shot_c128.yaml`
- `configs/agusa_recon_only_c128.yaml`
- `configs/agusa_pred_only_c128.yaml`
- `configs/agusa_bifoa_c128.yaml`
- `configs/agusa_srj_pred_only_fullv3_v3w100_addw001_c128.yaml`
- `configs/agusa_srj_bifoa_fullv3_v3w100_addw001_tgw01_c128.yaml`
- `configs/rq3_c128_k26_hardce_h2048x2_20k.yaml`
- `configs/rq3_c128_k26_hardce_h1024x2_20k.yaml`
- `configs/rq3_sdj_c128_k26_hardce_h1024x2_v3w1_s0_200e.yaml`
- `configs/rq3_sdj_c128_k26_hardce_h1024x2_v3w3_s0_200e.yaml`
- `configs/rq3_sdj_c128_k26_hardce_h1024x2_encscale0_s0_200e.yaml`
- `configs/rq3_sdj_c128_k26_hardce_h1024x2_encscale001_s0_200e.yaml`
- `configs/rq3_vvi_exact_c128_k26_v3only_s0_200e.yaml`
- `configs/rq3_sdj_c128_k26_h1024x2_semgate165_cap01_s0_200e.yaml`

Config switches:

- `operation_space: identity|native_vq|pca|learned` selects the content space used by the plus net.
- `native_vq` directly exposes the V3 atom dimension (for example D4 or D8) to
  the plus-net while retaining the lifted 512D representation only for decoding.
- `operation_dim: 2|4|8|...` sets the PCA or learned bottleneck dimension.
- With `native_vq`, `operation_dim` must equal V3 `vq_codebook_dim`; this is the
  preferred mode for measuring whether a small addition model can use compact
  discrete codes without a second downstream PCA fit.
- `v3_checkpoint: best|current` resolves the corresponding VVI metadata beside
  `v3_config`, so probe configs remain valid when macro-best is replaced.
- `projector_recon_loss_weight` anchors a learned projector with an autoencoder reconstruction loss.
- `prediction_mode: content|code_logits` selects MSE+STE content prediction or direct VQ-code logits.
- `target_vq_ce_loss_weight` enables CE against the V3 VQ index of the observed target image `x_c`.
- `target_vq_ce_mode: hard|soft` selects exact target-index CE or codebook-distance soft CE.
- `target_grad_weight`, `target_grad_start_step`, and `target_grad_warmup_steps`
  control the separated `c`-encoder gradient. The default weight `0` preserves
  the historical detached-target objective.
- `train_input_mode: v3_page_sync` enables SSJ-VQ+ same-style page training for joint V3 runs.
- `train_input_mode: v3_page_plus_triplet` enables SDJ-VQ+: original same-style
  V3 pages and independent mixed-style, seen-palette addition triplets are
  consumed in the same optimizer step.
- `plus_hidden_dim`, `plus_hidden_layers`, `learning_rate`, and `max_steps` are the first knobs for bigger-net, LR, and longer overfit sweeps.
- `vis_sample_seed` controls reproducible random sampling for `triplet_grid_step_<N>.png`; if omitted, `seed` is used.
- `triplet_grid_keep_last` controls how many `triplet_grid_step_<N>.png` files to keep per run; default is `3`, and `0` means keep all.

## SSJ-VQ+ Joint Training Entry

The same-style joint V3 plus addition entry is named **Style-Synchronous Joint
VQ-Plus**, abbreviated **SSJ-VQ+**.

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
    Gather --> CC["c_c"]
    CA --> Plus["ContentPlusNet"]
    CB --> Plus
    Plus --> Raw["pred_raw"]
    Raw --> PredVQ["nearest V3 VQ + STE"]
    PredVQ --> Pred["pred_vq"]
    Pred --> PredLoss["prediction loss: distance(pred_vq, stopgrad c_c)"]
    CC --> PredLoss
    Pred --> TargetLoss["optional target loss: w(t) distance(stopgrad pred_vq, c_c)"]
    CC --> TargetLoss

    V3Loss --> Total["total loss"]
    PredLoss --> Total
    TargetLoss --> Total
    Total --> Update["AdamW updates plus-net LR and V3 LR param groups"]
```

Available SSJ-VQ+ configs:

- `configs/ssj_vq_plus_h4096x4_lr3e4_msel1_frozen_codebook.yaml`
- `configs/ssj_vq_plus_h4096x4_lr3e4_msel1_open_codebook.yaml`
- `configs/ssj_vq_plus_h4096x4_lr3e4_msel1_staged_predvq.yaml`

These configs are retained for reproduction. Their scientific outcomes and the
decision not to expand the C512 same-page SSJ family are recorded in
[RQ3](../research/directions/RQ3_JOINT_TRAINING.md).

Notes:

- SSJ-VQ+ uses `v3_page_sync`; a random-style triplet must never be treated as
  the page sample for the original V3 loss.
- Addition triples are gathered from within each same-style page, not loaded as independent random-style fragments.
- Labels, numbers, letters, and style names are allowed for construction and diagnostics only; they are not loss targets.

## SDJ-VQ+ Joint Training Entry

**Seen-Style Dual-Stream Joint VQ-Plus (SDJ-VQ+)** keeps V3's original sample
assumption while allowing arithmetic fragments to have different source styles:

```text
same-style page loader --------> random-init V3 ------> full V3 loss
                                      ^
mixed seen-style triplet loader ---- encoder ----> random-init plus 1024x2
                                                   | hard VQ CE on a/b
                                                   + latent MSE+L1 on c
```

Only the page stream updates V3's EMA codebook. The triplet stream preserves BN
running statistics but still sends gradients into the encoder. Static V3 weights
and a fixed `1e-3` encoder scale failed because they did not bound relative
arithmetic pressure. The current parity pair therefore uses filesystem/glob page
order and VVI's original loader-to-VQ global RNG sequence. Its health arm uses `v3_page_only`, so
it does not construct an addition model. Its matched joint arm trains plus-net
from step 1 but keeps arithmetic-to-V3 gradients off through step `107900`, then
warms them up for five epochs with a hard arithmetic/V3 encoder-gradient ratio
cap of `0.1`.

Submit a long run with the Bash launcher so SLURM's default `/bin/sh` does not
interfere with conda activation or pipeline failure handling:

```bash
RUN_NAME="$(date +%Y%m%d-%H%M)__rq3_vvi_exact_c128_k26_v3only_s0_200e"
mkdir -p "runs/${RUN_NAME}"
sbatch -p ws-ia -N 1 --gres=gpu:1 --mem=32G -c 4 --time=24:00:00 \
  --output="runs/${RUN_NAME}/slurm-%j.out" \
  --wrap="bash scripts/run_train_slurm.sh \
configs/rq3_vvi_exact_c128_k26_v3only_s0_200e.yaml ${RUN_NAME}"
```

## AOST Oracle Sufficiency Test

**Arithmetic-Oracle Sufficiency Test (AOST)** first trains a deliberately
label-supervised perfect operator, then removes labels and freezes that operator
for source-domain joint training. **Hungarian-Canonical Frozen Operator Joint
Training (HCFO-JT)** is an upper-bound diagnostic, not a label-free method.

The oracle gate requires perfect accuracy on all 231 canonical A-U pairs and a
worst-pair target probability of at least `.99` for five evaluations. The three
joint jobs use `afterok` on the teacher job, so a failed gate prevents them from
starting.

Submit the complete study with:

```bash
bash scripts/submit_aost.sh
```

This submits one prerequisite teacher job followed by three joint jobs. With
two available GPUs, SLURM runs two joint arms and keeps the third pending. The
canonical mapping is generated from source `train` pages at
`experiment_records/aost/c128_k26_epoch165_hungarian_mapping.json`.

## AGUSA And BiFOA

AGUSA adaptation uses `python -m src.adapt`. The complete hypothesis, controls,
and success gates are canonical in [RQ4](../research/directions/RQ4_AGUSA.md).

![AGUSA with Bidirectional Frozen-Operator Adaptation](figures/arithmetic_guided_unseen_style_adaptation.png)

Operational invariants:

- Source V3: C128/S512/K26 macro-best epoch 165.
- Teacher A checkpoint:
  `runs/20260809-1744__agusa_c128_k26_hardce_teacher_20k/best_1.pt`.
- The plus-net, source codebook, decoder, style head, and BatchNorm running
  statistics remain frozen during adaptation.
- Codebook and plus drift must remain exactly zero.
- Formal adaptation runs default to 10000 steps. A longer run must be registered
  as a separate continuation so the original budget and selected checkpoint
  remain auditable.

Generate the reproducible OOD dataset on a compute node:

```bash
srun -p ws-ia -N 1 --mem=16G --cpus-per-task=4 --time=00:30:00 bash -lc '
  source ~/miniconda3/etc/profile.d/conda.sh
  conda activate xuanjie
  cd /home/xuanjie.liu/Projects/variance-versus-invariance
  python -m dataset.uppercase_letters.generate_ood_styles \
    --output_dir ../data/UppercaseLettersOODColors \
    --workers 4
'
```

Run an adaptation arm with the qualified Teacher A:

```bash
python -m src.adapt \
  --config configs/agusa_bifoa_c128.yaml \
  --source_plus_checkpoint runs/20260809-1744__agusa_c128_k26_hardce_teacher_20k/best_1.pt \
  --run_name "$(date +%Y%m%d-%H%M)__agusa_bifoa_c128_seed0"
```

After all confirmatory arms finish, compute the pre-registered paired bootstrap:

```bash
python scripts/analyze_agusa.py \
  --bifoa runs/<bifoa-s0>/adaptation_summary.json runs/<bifoa-s1>/adaptation_summary.json runs/<bifoa-s2>/adaptation_summary.json \
  --zero_shot runs/<zero-shot>/adaptation_summary.json \
  --recon_only runs/<recon-s0>/adaptation_summary.json runs/<recon-s1>/adaptation_summary.json runs/<recon-s2>/adaptation_summary.json \
  --pred_only runs/<pred-s0>/adaptation_summary.json runs/<pred-s1>/adaptation_summary.json runs/<pred-s2>/adaptation_summary.json \
  --output experiment_records/agusa_seed012_bootstrap.json
```

The script resamples adaptation seeds and then matched OOD pages within each
selected seed. It reports the paired A-U mean difference and 95% interval for
BiFOA against every control.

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

## HEX V2 Addition Data And Operators

HEX operator runs use the immutable corrected source pages at
`../data/HexDigitsV2`. Generate the zero-copy addition view and OOD color
pages only on a `ws-*` compute node:

```bash
srun --partition=ws-ia --nodes=1 --ntasks=1 --cpus-per-task=4 \
  --gres=gpu:nvidia-rtx-5000-ada-generation:1 --mem=16G --time=00:45:00 \
  bash -lc '
    source ~/miniconda3/etc/profile.d/conda.sh
    conda activate xuanjie
    cd /home/xuanjie.liu/Projects/v5
    python scripts/generate_hex_datasets.py --workers 4
  '
```

Generated assets:

- `../data/HexAdditionV2/manifest.json`: all 136 ordered single-digit
  additions `a+b<=f`; it references source pages and does not duplicate pixels.
- `../data/HexDigitsV2OODColors/{adapt,val,test}`: renderer-v2 HEX pages in
  the eight disjoint OOD colors, with 256/64/256 pages per style.

The matched REPO and page-mean frozen-V3 operator configs are
`configs/hex_k16_repo_hardce_h2048x3_20k.yaml` and
`configs/hex_k16_repo_mean_hardce_h2048x3_20k.yaml`. Both use hard target-VQ
CE, a 2048x3 MLP, all 136 pairs, and 16 deterministic image triplets per pair
at evaluation.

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

The V3 codebook atom id is not assumed to match the semantic label id. The run estimates an atom-to-symbol majority mapping from the configured source train pages and saves it in `v3_codebook_mapping.json`; the legacy `code_to_letter` JSON key is retained for compatibility.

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
## V3-only OOD Fine-tuning (2026-10-20)

These arithmetic-free baselines use an independent entry point:

```bash
python -m src.finetune_v3 \
  --config configs/hex_rank2_v3only_ood_mean_10k.yaml \
  --run_name YYYYMMDD-HHMM__hex_rank2_v3only_ood_mean_s0_10k
```

Run Python only inside a SLURM allocation. For unattended jobs, submit the
repository wrapper using `sbatch --chdir=/home/xuanjie.liu/Projects/v5 --wrap=...`
with the usual `ws-ia` GPU/CPU/memory limits:
`bash scripts/run_finetune_v3_slurm.sh CONFIG RUN_NAME`.
Use `hex_rank2_v3only_ood_fragment_10k.yaml` for non-averaged style.
The configs differ only in name and decoder style aggregation.

Defaults: 10k steps, eval250, visual1000, plus baseline/best/final bundles.
Source pages provide eval diagnostics only. Checkpoints include V3 and optimizer
but no plus-net. Inspect `pipeline.md`, `v3_effective_config.yaml`,
`vis/adaptation_curves.png`, `vis/loss_curves.png`, source/OOD reconstruction
and code-match images, foreground-color curves and per-style recognition.
This entry point starts fresh and refuses an existing metrics file; do not pass
these checkpoints to the teacher-requiring `evaluate_agusa_checkpoint.py`.
The final summary and `best_1_evaluation.json` already include isolated test
evaluation. See [config reference](CONFIG_REFERENCE.md#v3-only-ood-fine-tuning)
and [pipeline guide](PIPELINES.md#v3-only-ood-fine-tuning).

For image-budget-matched same-style triplet fine-tuning, use
`configs/hex_rank2_v3only_ood_triplet_structure1_10k.yaml` or
`configs/hex_rank2_v3only_ood_triplet_structure0_10k.yaml` with the same wrapper.
Both use170 triplets/510 images per step with no tail, fragment style, and fresh
RANK2 epoch59 initialization. Only the structure weight differs (1 versus0);
neither arm performs arithmetic. `validation_triplets.json` records the fixed
loss-validation inputs. Recognition and visualization retain balanced full pages.

For independent colors/pages within each triplet, use
`configs/hex_rank2_v3only_ood_randomtriplet_structure0_10k.yaml` with that wrapper.
It reuses the existing eight OOD colors, sampling a/b/c independently; no data
files need regeneration. The only config changes versus same-style structure0
are input mode and run name. Structure must stay0 and decoder style must remain
fragment. Each validation triple records three image paths/crop positions.

For matched data-budget controls, use the same config name with
`structure0_16ppstyle_10k.yaml`, `structure0_4ppstyle_10k.yaml` or
`structure0_1ppstyle_10k.yaml`.
They select16/4/1 fixed adapt pages per color (2048/512/128 eligible HEX images),
using nested seed0 subsets while retaining the same full batches and validation/test.
Inspect `training_data_manifest.json` to audit the exact selected page list.
Run the parameterized CUDA smoke inside a SLURM allocation:

```bash
PYTHONPATH=. python scripts/smoke_v3_finetuning.py \
  --stamp UNIQUE_STAMP --fewshot --pages-per-style 4
```

For the matched frozen-arithmetic control, use the same wrapper with
`configs/hex_rank2_finetune_codeRecon_1ppstyle_sub0_addw0049_10k.yaml` or its
`sub1` counterpart. Both use `adaptation_mode: v3_frozen_operator_ood`, retain
the baseline's trainable BN and V3-only checkpoint-selection objective, and
add frozen codeRecon on the same image triplets. Do not send these configs to
`src.adapt`. Run `scripts/check_frozen_operator_finetuning.py` with `PYTHONPATH=.`
inside a SLURM GPU allocation for training-only gradient calibration or
`--smoke-config CONFIG` for a10-step smoke. These are engineering diagnostics,
not formal evidence. Details: [pipeline](PIPELINES.md#fine-tuning-with-frozen-coderecon)
and [config fields](CONFIG_REFERENCE.md#frozen-operator-fine-tuning).

The October25 follow-ups use the same entry point and wrapper:

- `hex_rank2_finetune_codeRecon_1ppstyle_sub{0,1}_addw0005_10k.yaml`:
  matched lower arithmetic weight0.0005, target weight1; no re-calibration.
- `hex_rank2_v3only_ood_randomtriplet_structure0_bnfixed_10k.yaml`:
  source BN running statistics fixed; affine parameters remain trainable.
- `hex_rank2_v3only_ood_randomtriplet_structure0_oldhp_10k.yaml`:
  LR3e-6, weight decay0, observed-input reconstruction weight3; BN still updates.

All start fresh, run10k steps, and retain batch170 and the original evaluation
pools. The last two retain all256 images per color/symbol and have no plus-net.
An explicit V3-only config can be smoke-tested on an allocated GPU with
`PYTHONPATH=. python scripts/smoke_v3_finetuning.py --stamp UNIQUE --config CONFIG`.

The October31 H24 image-codebook controls use the same fine-tuning wrapper:

- `hex_rank2_v3only_ood_randomtriplet_structure0_1ppstyle_subset1_opencb_10k.yaml`
- `hex_rank2_finetune_codeRecon_1ppstyle_sub1_addw0049_opencb_10k.yaml`

Only `ood_update_codebook:true` differs from the corresponding frozen-codebook
subset1 recipes. Native image EMA is enabled; plus stays frozen and prediction
VQ never updates EMA. Both start fresh for10k. Use
`PYTHONPATH=. python scripts/check_open_codebook_finetuning.py` inside a SLURM
GPU allocation for the two10-step smoke cases. It checks actual image-EMA
changes, unchanged prediction/eval VQ state, exact teacher freeze and matched
training subsets. The historical smoke scripts above assert frozen VQ and are
not the correct checker for these opt-in open-codebook configs.
## Seen-style New-content Fine-tuning

The new `src.finetune_content` entrypoint learns uppercase A-F, optionally
replaying old0-9/a-f. It does not use addition. Run all commands below ONLY
inside an allocated compute node after activating `xuanjie`.

```bash
python scripts/generate_hex_new_content.py
python -m src.finetune_content --config configs/hex_rank2_newcontent_k22_replay0_v3loss0_s0_10k.yaml --prepare
```

Generation and preparation are one-time, refuse overwrite, and create
`../data/HexDigitsV2NewContent` plus
`runs/shared/hex_rank2_k22_uppercase_AF_s0/expanded_initial.pt`.
The other three configs reuse that exact initialization. Four CUDA preflight
arms are available through `python scripts/check_content_expansion.py`.

Submit a formal arm from the login node using the existing SLURM allocation
pattern (Python runs only inside the batch job):

```bash
RUN_NAME="$(date +%Y%m%d-%H%M)__hex_rank2_newcontent_k22_replay0_v3loss0_s0_10k"
sbatch --partition=ws-ia --nodes=1 --ntasks=1 --cpus-per-task=4 \
  --gres=gpu:nvidia-rtx-5000-ada-generation:1 --mem=32G --time=24:00:00 \
  --chdir=/home/xuanjie.liu/Projects/v5 --output="runs/${RUN_NAME}.slurm.log" \
  --wrap="bash scripts/run_finetune_content_slurm.sh configs/hex_rank2_newcontent_k22_replay0_v3loss0_s0_10k.yaml ${RUN_NAME}"
```

See [RQ5](../research/directions/RQ5_NEW_CONTENT.md),
[pipeline](PIPELINES.md#new-content-expansion-finetune_content) and
[config reference](CONFIG_REFERENCE.md#seen-style-new-content-fine-tuning).

To continue a completed SSCE run with the single mixed-image forward, use
`configs/hex_rank2_newcontent_k22_mixed_replay1_v3loss0_cont40k.yaml` (or the
`v3loss1` variant) through the same wrapper and a NEW dated run name. These
configs restore the respective10k `latest.pt` plus AdamW state and target
cumulative40000 steps, i.e.30000 additional updates. Do not use `--prepare`.
`--max_steps` always denotes the cumulative target, not an increment.

GPU preflight: `python scripts/check_content_mixed_resume.py`, inside an
allocation. It checks exact optimizer/model restoration, full768-image batches,
one encoder/decoder call and one update per active BN, intact page losses,
image-only EMA and read-only22-code evaluation/visuals. Parent artifacts are
never overwritten. Joint confusion/usage and reconstruction are rendered every
1000 steps, plus initial/resume/final/best; scalar/current-map evaluation remains
every250 steps. See [RQ5 continuation](../research/directions/RQ5_NEW_CONTENT.md#h2-mixed-forward-continuation-2026-11-01).

### All-new-style old16 + new6 (H5)

Use the same K32 mixed replay1 path with BOTH vocabularies in new colors.
Inside a CUDA compute allocation, with `xuanjie` activated:

```bash
python scripts/generate_hex_allcontent_ood.py --workers 4
python scripts/check_content_k32.py --allcontent-ood
```

Generation refuses overwrite. It creates
`../data/HexDigitsV2AllContentOODColors/{old,new}/{train,val,test}`, with256/64/256
pages per color, each page containing all16 or6 glyphs of its domain. The
preflight prepares the shared expansion if missing, audits manifests/page
loaders, and smoke-tests both full768-image arms. It does not submit training.
Submit `configs/hex_rank2_allcontent_ood_k32_mixed_replay1_v3loss{0,1}_s0_10k.yaml`
through the same `run_finetune_content_slurm.sh` wrapper above with distinct
dated run names. Do not point these configs at an old-data expansion or resume
a trained replay1 model. `old_*` metrics now mean old CONTENT in new colors.
Original old-color retention is not measured by those fields.
