# V5 Config Reference

This document is the source of truth for V5 training config fields. Whenever a
config-related field is added, removed, renamed, or changes meaning in code,
update this file in the same change.

## Maintenance Rule

- Any key read from `config[...]`, `config.get(...)`, or exposed as a CLI override in `src/train.py` must be documented here.
- Any key written into resolved run configs by the trainer should be documented under "Runtime-resolved fields".
- If a field is only meaningful for one method family, say so explicitly.
- Keep example configs and this reference synchronized.

## Run Identity And Environment

- `run_name`
  - Output subdirectory name under `output_root`.
  - Recommended format: `YYYYMMDD-HHMM__experiment_slug`.
  - Also settable through `--run_name`.

- `output_root`
  - Root directory for run artifacts.
  - Usually `runs`.
  - Final output path is `output_root/run_name`.

- `device`
  - Requested torch device.
  - Usually `cuda`; falls back to CPU only if CUDA is unavailable.
  - For real experiments, verify CUDA before training.

- `seed`
  - Global random seed for Python, NumPy, torch, CUDA, dataloader sampling, and default visualization sampling.

## V3 Inputs

- `v3_root`
  - Path to the V3 project root, used to import the V3 model factory.

- `v3_config`
  - Path to the pretrained V3 config used to rebuild the V3 model architecture.
  - Also settable through `--v3_config`.

- `v3_checkpoint`
  - Path to the pretrained V3 checkpoint loaded before V5 training.
  - `best` and `current` resolve through `best_macro_atom_purity.json` and
    `current_checkpoint.json` beside `v3_config`, respectively.
  - Also settable through `--v3_checkpoint`.

- `content_dim`
  - Expected V3 content embedding dimension.
  - Must match `d_emb_c` in the V3 config; current uppercase V3 uses `512`.

## Joint V3 Training

- `train_v3`
  - If `false`, V3 is frozen and only the addition/projector modules train.
  - If `true`, V3 parameters are trainable and saved in V5 checkpoints.
  - Requires `train_input_mode: v3_page_sync`; fixed cached V3 codes cannot move with a trainable V3, and random-style triplet batches violate the V3 same-style sample assumption.

- `v3_learning_rate`
  - Learning rate for the V3 optimizer parameter group when `train_v3: true`.
  - Defaults to `learning_rate` if omitted.

- `v3_weight_decay`
  - Weight decay for the V3 optimizer parameter group when `train_v3: true`.
  - Defaults to `weight_decay` if omitted.

- `v3_freeze_codebook`
  - Controls whether image-encoding V3 quantization freezes the VQ codebook.
  - Defaults to `not train_v3`.
  - For joint V3 runs, `false` lets V3's own encode/reconstruction path update the VQ codebook.

- `v3_recon_loss_weight`
  - Weight on V3 image reconstruction loss.
  - Legacy triplet-image reconstruction anchor; not used by Style-Synchronous Joint VQ-Plus.
  - Loss form: `MSE(v3.decode(content_vq, style), input_images)`.

- `v3_loss_weight`
  - Weight on the full original V3 loss when `train_input_mode: v3_page_sync`.
  - The full V3 loss includes reconstruction, content, style, sample, fragment, and commit terms from the pretrained V3 config.
  - Defaults to `0.0` if omitted.

- `pred_freeze_codebook`
  - Controls only prediction-branch quantization of `plus_net(a,b)`.
  - If `true`, predicted raw content is snapped to nearest VQ code without updating the V3 codebook.
  - This is usually safer for joint training because predicted codes do not drag the codebook.
  - If `false`, prediction-branch quantization may update the V3 codebook during training.
  - This is useful for testing whether the addition task can reshape V3's content codebook, but it needs reconstruction and diagnostics to watch for drift or collapse.

- `pred_codebook_update_start_step`
  - Only meaningful when `pred_freeze_codebook: false`.
  - Prediction-branch codebook updates stay frozen through this step.
  - With value `10000`, the first eligible update is after step `10000`.
  - Defaults to `0`, preserving the old behavior when omitted.

- `pred_codebook_update_interval`
  - Only meaningful when `pred_freeze_codebook: false`.
  - After `pred_codebook_update_start_step`, allow prediction-branch codebook updates every N optimizer steps.
  - Defaults to `1`.

- `pred_codebook_ema_update_weight`
  - Optional multiplier passed to V3's `VectorQuantize(..., ema_update_weight=...)` for prediction-branch codebook updates.
  - For EMA VQ, this scales the codebook update strength without changing the addition loss weight.
  - If omitted, VQ uses its default EMA update strength.

- `pred_codebook_max_l2_from_init`
  - Optional drift guard for prediction-branch codebook updates.
  - If mean codebook L2 drift from the run-start V3 codebook is above this threshold, prediction-branch updates are temporarily frozen.
  - V3's own same-style image path can still update the codebook.

## Data And Triplet Split

- `letter_train_dir`
  - Path to uppercase train images.
  - Used for train triplet sampling and V3 code-to-letter mapping.

- `letter_eval_dir`
  - Path to uppercase eval/test images.
  - Used for eval triplets.

- `letter_val_dir`
  - Optional path to same-style uppercase validation pages for V3 page-sync eval.
  - If omitted, `letter_eval_dir` is used for V3 page-sync eval.

- `number_min`
  - Minimum integer included in the addition universe.
  - Current experiments use `0`.

- `number_max`
  - Maximum integer included in the addition universe.
  - Current experiments use `20`, corresponding to letters `A` through `U`.

- `fragment_len`
  - Image fragment length expected by the V3 uppercase loader/model.
  - Current uppercase experiments use `32`.

- `triplet_split_mode`
  - `random`: split valid ordered triplets into train/eval by `train_ratio`.
  - `all`: use all valid ordered triplets for both train and eval.

- `train_ratio`
  - Fraction of ordered triplets used for training when `triplet_split_mode: random`.
  - Kept in all configs for compatibility, even when `triplet_split_mode: all`.

- `split_seed`
  - Random seed for the triplet train/eval split when `triplet_split_mode: random`.

- `train_input_mode`
  - `image`: sample triplet images and encode them through V3 during training.
  - `fixed_v3_codes`: precompute fixed V3 VQ codes once, then train only on cached codes.
  - `v3_page_sync`: train from same-style V3 page samples, then gather addition triples from within each page.
  - `fixed_v3_codes` is faster and useful for plus-net overfit/capacity sweeps, but it is incompatible with `train_v3: true`.
  - `v3_page_sync` is the only valid mode for `train_v3: true`.

- `v3_n_fragments`
  - Number of same-style page fragments per V3 page-sync sample.
  - Uppercase V3 uses `26`.

- `addition_triplets_per_page`
  - Number of valid addition triples sampled from each same-style page sample in `v3_page_sync`.
  - For example, with batch size `8` and value `8`, each optimizer step trains addition on `64` page-synchronous triples.

## Training Schedule And Optimizer

- `batch_size`
  - Training batch size.
  - For `fixed_v3_codes`, this is the number of cached triplets sampled per step.
  - For `image`, this is the number of image triplets loaded and encoded per step.

- `eval_batch_size`
  - Batch size for eval, V3 mapping estimation, PCA fitting, and fixed-code precompute.
  - Defaults to `batch_size` if omitted.

- `v3_eval_batch_size`
  - Batch size for V3 page-sync loss evaluation.
  - Defaults to `batch_size` if omitted.

- `v3_eval_max_batches`
  - Optional cap on V3 page-sync eval batches per metrics row.
  - `0` means evaluate the full page loader.

- `num_workers`
  - Number of dataloader workers for training image batches.
  - Current configs usually use `0`.

- `pin_memory`
  - Passed to the training DataLoader.
  - Useful for CUDA image-input training, especially joint V3 runs.
  - Defaults to `false` if omitted.

- `dataloader_prefetch_factor`
  - Passed to the training DataLoader when `num_workers > 0`.
  - Controls how many batches each worker prefetches.
  - Omit or set to `null` to use PyTorch's default behavior.

- `max_steps`
  - Final optimizer step to train to.
  - When resuming, training starts at `checkpoint_step + 1` and stops at this value.

- `eval_interval`
  - Evaluate, write metrics, save checkpoints, and write visuals every this many steps.
  - The trainer also evaluates at the first step after start/resume and at `max_steps`.

- `learning_rate`
  - Learning rate for addition model parameters.
  - Also used as V3 LR fallback if `v3_learning_rate` is omitted.

- `weight_decay`
  - AdamW weight decay for addition model parameters.

- `save_top_k`
  - Number of best checkpoints to keep as `best_<rank>.pt`, ranked by eval loss.
  - Current artifact policy prefers `1`.

## Addition Model

- `plus_operator`
  - `mlp`: use `ContentPlusNet`, the standard MLP plus network.
  - `additive`: use a constrained learned additive operator.
  - `additive` currently requires `prediction_mode: content`.

- `plus_hidden_dim`
  - Hidden width for `plus_operator: mlp`.

- `plus_hidden_layers`
  - Number of hidden layers for `plus_operator: mlp`.
  - `0` means a single linear layer from concatenated inputs to output.

- `additive_learn_scale`
  - Only used with `plus_operator: additive`.
  - If true, learn separate elementwise scales for left and right operands.
  - Defaults to `true`.

- `additive_learn_bias`
  - Only used with `plus_operator: additive`.
  - If true, learn an elementwise bias.
  - Defaults to `true`.

## Operation Space And Projectors

- `operation_space`
  - `identity`: plus-net operates directly in V3 content/VQ space.
  - `native_vq`: plus-net consumes and predicts the V3 codebook's native
    `vq_codebook_dim` representation. The 512D lifted code remains available to
    the V3 decoder, but it is not visible to the addition model.
  - `pca`: project content through a fixed PCA bottleneck, apply plus-net there, decode back.
  - `learned`: train a learned encoder/decoder projector around the plus-net.
  - Also settable through `--operation_space`.

- `operation_dim`
  - Dimension of the operation space.
  - For `identity`, should match `content_dim`.
  - For `native_vq`, must exactly match the loaded V3 codebook dimension.
  - For `pca` or `learned`, this is the bottleneck dimension.
  - Also settable through `--operation_dim`.

`native_vq` is distinct from fitting another downstream PCA projector: indices
select D-dimensional atoms directly, low-dimensional predictions are requantized
against those atoms with STE, and only then lifted through V3's projection for
image decoding. When the V3 config sets `freeze_vq_projection: true`, V5 joint
training also keeps `project_in` and `project_out` frozen so addition gradients
cannot evade the compact interface by rotating it.

- `projector_fit_max_pages`
  - Max train pages used to fit PCA when `operation_space: pca`.
  - Defaults to `mapping_max_pages` if omitted.

- `projector_hidden_dim`
  - Hidden width for learned projector encoder/decoder when `operation_space: learned`.
  - Defaults to `1024`.

- `projector_hidden_layers`
  - Hidden layer count for learned projector encoder/decoder when `operation_space: learned`.
  - Defaults to `1`.

- `projector_recon_loss_weight`
  - Weight on learned/PCA projector reconstruction loss.
  - Loss form: `MSE(projector.decode(projector.encode(content)), content)`.
  - Usually used to keep a learned bottleneck from collapsing.

## Prediction Mode

- `prediction_mode`
  - `content`: plus-net predicts a raw content vector, then STE-quantizes to nearest V3 VQ code.
  - `code_logits`: plus-net predicts logits over V3 VQ atoms, then uses softmax plus straight-through hard argmax.

## Loss Weights

- `plus_loss_weight`
  - Weight on the main VQ-space MSE addition loss.
  - Loss form: `MSE(pred_vq, target_vq)`.

- `plus_l1_loss_weight`
  - Weight on optional VQ-space L1 addition loss.
  - Loss form: `L1(pred_vq, target_vq)`.
  - Defaults to `0.0`; use this for MSE+L1 Direct VQ-Plus sweeps.

- `target_grad_weight`
  - Maximum weight of the separated target-direction addition loss.
  - Prediction direction: `distance(pred_vq, target_vq.detach())`; it updates the
    plus-net and, when V3 is trainable, the `a/b` encoder paths.
  - Target direction: `target_grad_weight * distance(pred_vq.detach(), target_vq)`;
    it updates only the `c` encoder path and cannot update the plus-net or
    prediction branch.
  - Both directions use the configured MSE and L1 weights.
  - Defaults to `0.0`, which exactly preserves the historical detached-target
    objective.
  - A positive value requires a trainable V3 image/page path. It is rejected for
    `fixed_v3_codes`, where there is no encoder graph to update.

- `target_grad_start_step`
  - First optimizer step at which the target-direction weight may become nonzero.
  - Defaults to `0`.

- `target_grad_warmup_steps`
  - Number of steps over which the effective target-direction weight rises
    linearly from zero to `target_grad_weight` after `target_grad_start_step`.
  - `0` enables the full weight immediately at the start step.

- `raw_plus_loss_weight`
  - Weight on raw-output MSE before final VQ snapping.
  - Only applied when `pred_raw.shape == target_vq.shape`.
  - Defaults to `0.0`.

- `pred_commit_loss_weight`
  - Weight on prediction commitment loss.
  - For content prediction, this pulls `pred_raw` toward its nearest hard VQ code.
  - Loss form: `MSE(pred_raw, nearest_code.detach())`.

- `use_symmetry`
  - Enables full-symmetry consistency loss.
  - Current label-free direct experiments often set this to `false`.

- `symmetry_loss_weight`
  - Weight on full-symmetry consistency loss when `use_symmetry: true`.

## Target VQ Cross-Entropy

- `target_vq_ce_loss_weight`
  - Weight on differentiable CE against the observed target image's V3 VQ index.
  - This is label-free with respect to number/letter labels, but it does use the target image's VQ atom as a discrete target.

- `target_vq_ce_temperature`
  - Temperature used when converting content-codebook distances into logits for CE from content prediction.

- `target_vq_ce_mode`
  - `hard`: CE target is the exact observed target VQ index.
  - `soft`: CE target is a soft distribution based on distance from target content to codebook atoms.

- `target_vq_soft_temperature`
  - Soft target temperature for `target_vq_ce_mode: soft`.

- `target_vq_soft_top_k`
  - If positive, keep only the nearest `k` codebook atoms in the soft target distribution.
  - `0` means use all atoms.

## V3 Code Mapping And Diagnostics

- `mapping_max_pages`
  - Max train pages used to estimate the diagnostic V3 code-to-letter mapping.
  - This mapping is used for `number_accuracy`, heatmaps, and confusion plots only.
  - It must not be used as a training target in label-free experiments.

- `v3_diag_interval`
  - For `train_v3: true`, controls how often expensive V3 diagnostics are recomputed.
  - The trainer still runs diagnostics at the first evaluated step after start/resume and at `max_steps`.
  - Non-diagnostic eval rows keep the same CSV columns and leave V3 diagnostic fields empty.
  - Defaults to `eval_interval` if omitted.

- `v3_diag_max_pages`
  - Max train pages used for V3 diagnostics such as one-to-one mapping, style leakage, and codebook drift.
  - Defaults to `mapping_max_pages` if omitted.

### V3 diagnostic metrics written by the trainer

These are metrics columns, not input config keys.

- `train_v3_recon_loss`, `eval_v3_recon_loss`
  - Reconstruction MSE over deterministic train/eval triplet loaders.

- `optim_v3_total_loss`, `optim_v3_content_loss`, `optim_v3_style_loss`, `optim_v3_sample_loss`, `optim_v3_fragment_loss`, `optim_v3_commit_loss`
  - Full V3 loss components on the optimizer batch for `train_input_mode: v3_page_sync`.

- `train_v3_total_loss`, `eval_v3_total_loss`
  - Full V3 loss evaluated on deterministic same-style page loaders for `train_input_mode: v3_page_sync`.

- `v3_diag_label_majority_micro_purity`
  - For each number/letter label, find its majority VQ code; this is the micro-averaged purity of label-to-code concentration.

- `v3_diag_code_majority_micro_purity`
  - For each observed VQ code, find its majority number/letter label; this is the micro-averaged purity of code-to-label specificity.

- `v3_diag_unique_majority_codes`, `v3_diag_one_to_one_label_fraction`, `v3_diag_one_to_one_score`
  - Summaries of how close the content VQ mapping is to a one-label-per-code relationship.

- `v3_diag_content_style_majority_micro_purity`, `v3_diag_content_style_leakage_over_chance`
  - Diagnostics for style leakage into content codes.
  - Lower is better for disentanglement.

- `v3_diag_codebook_l2_from_init`, `v3_diag_codebook_rms_from_init`
  - Distance from the pretrained V3 codebook at run start.
  - Useful when `pred_freeze_codebook: false`.

- `optim_pred_codebook_update_enabled`
  - `1.0` if the optimizer step allowed prediction-branch codebook updates, otherwise `0.0`.

- `optim_pred_codebook_ema_update_weight`
  - Effective EMA update weight used by prediction-branch VQ on the optimizer step.
  - `0.0` means no prediction-branch codebook update happened.

- `optim_codebook_l2_from_init`
  - Mean codebook L2 drift after the optimizer step.
  - Written on every metrics row, unlike the heavier V3 diagnostics that run only at `v3_diag_interval`.

- `optim_weighted_v3_loss`, `optim_weighted_addition_loss`
  - Weighted loss contributions that sum to `optim_loss`.
  - Useful for checking whether V3 stabilization has enough scale relative to the addition objective.

- `optim_pred_direction_loss`
  - Weighted MSE+L1 prediction-direction loss against `target_vq.detach()`.

- `optim_target_grad_mse_loss`, `optim_target_grad_l1_loss`, `optim_target_direction_loss`
  - Unweighted target-branch MSE/L1 terms and their scheduled weighted sum.
  - The target branch uses `pred_vq.detach()`, so these columns isolate the signal
    sent to the `c` encoder path.

- `optim_target_grad_weight`
  - Effective target-direction weight after start-step and warmup scheduling.

## AGUSA Adaptation

These keys are consumed by the separate `python -m src.adapt` entry point. AGUSA
means Arithmetic-Guided Unseen-Style Adaptation; its BiFOA arm freezes the
pretrained arithmetic operator and adapts only V3's shared visual trunk and
content head.

- `adaptation_mode`
  - `zero_shot`: evaluate the frozen source model without optimization.
  - `recon_only`: update the permitted encoder parameters through a frozen-decoder reconstruction objective.
  - `pred_only`: update the encoder with only the prediction-direction arithmetic loss.
  - `bifoa`: update the encoder with separated prediction- and target-direction arithmetic losses.

- `source_plus_checkpoint`
  - Checkpoint for the pretrained source-style addition teacher.
  - Must match the loaded V3 content dimension, operation space, prediction mode,
    and plus-net architecture. The adaptation entry freezes it completely.

- `source_mapping_dir`
  - Seen-style page directory used once to estimate the fixed source
    code-to-letter evaluation mapping. This mapping never enters adaptation loss.

- `seen_test_dir`
  - Seen-style held-out pages used to measure source-domain retention before and
    after adaptation.

- `ood_adapt_dir`, `ood_val_dir`, `ood_test_dir`
  - Disjoint unseen-style page splits.
  - `adapt` supplies optimization batches, `val` supplies model-selection and
    diagnostic curves, and `test` is read only at step 0 and the final checkpoint.

- `mapping_batch_size`
  - Batch size used to estimate the fixed source code-to-letter mapping.

- `mapping_max_pages`
  - Maximum seen-style pages used for the fixed source mapping. `0` uses all pages.

- `val_max_pages`
  - Optional cap on OOD validation pages per periodic evaluation. `0` uses all pages.

- `seen_test_max_pages`
  - Optional cap on seen-style retention pages. Formal runs use `0` for all pages.

- `eval_page_batch_size`
  - Page batch size for OOD/seen recognition evaluation in `src.adapt`.

- `encoder_learning_rate`, `encoder_weight_decay`
  - AdamW settings for the only trainable adaptation parameters: V3's shared
    visual trunk and content head.

- `enforce_teacher_gate`
  - If true, abort trainable adaptation unless the selected teacher checkpoint's
    stored seen-style accuracies pass both thresholds below.
  - `--disable_teacher_gate` is reserved for short infrastructure smoke tests.

- `teacher_number_accuracy_min`, `teacher_code_accuracy_min`
  - Minimum diagnostic number accuracy and exact-code accuracy required from the
    frozen source teacher. AGUSA defaults are `0.60` and `0.50`.

- `enforce_baseline_gate`
  - If true, abort trainable adaptation unless zero-shot OOD A-U accuracy lies
    between `baseline_accuracy_min` and `baseline_accuracy_max`.

- `baseline_accuracy_min`, `baseline_accuracy_max`
  - Pre-registered lower and upper bounds for a useful adaptation task: below the
    range is too hard, above it has too little headroom.

### AGUSA metrics

- `optim_pred_mse_loss`, `optim_pred_l1_loss`, `optim_pred_direction_loss`
  - Prediction-direction arithmetic losses that update the `a/b` encoder paths.

- `optim_target_mse_loss`, `optim_target_l1_loss`, `optim_target_direction_loss`
  - Target-direction arithmetic losses that update only the `c` encoder path.

- `effective_target_grad_weight`
  - Scheduled BiFOA target weight at the current step.

- `encoder_grad_norm`, `plus_grad_norm`
  - Gradient norms used to verify that the encoder moves while the teacher remains frozen.

- `codebook_max_abs_drift`, `plus_max_abs_drift`
  - Maximum absolute parameter drift from initialization. Both must remain exactly
    zero for a valid BiFOA run.

- `val_au_accuracy`, `val_az_accuracy`, `val_active_codes`, `val_usage_perplexity`,
  `val_oracle_one_to_one_accuracy`
  - OOD validation diagnostics under the fixed source mapping, plus code usage and
    an oracle one-to-one diagnostic. Labels are used only after inference.

- `page_records` in `baseline.json` and `adaptation_summary.json`
  - Per-page A-U/A-Z correct and total counts keyed by page path.
  - Enables paired hierarchical bootstrap across identical OOD test pages and
    adaptation seeds without storing per-image logits.

## Visualization

- `vis_num_examples`
  - Number of random eval/test triplets shown in each `triplet_grid_step_<N>.png`.

- `vis_sample_seed`
  - Optional seed for triplet-grid sampling.
  - If omitted, defaults to `seed`.

- `triplet_grid_keep_last`
  - Number of `triplet_grid_step_<N>.png` files to keep per run.
  - Defaults to `3`.
  - `0` disables pruning and keeps all triplet grids.

## Resume And CLI-Only Fields

These are usually passed as CLI overrides rather than written in static configs.

- `resume_checkpoint`
  - Path to a V5 checkpoint to resume from.
  - Also settable through `--resume_checkpoint`.

- `resume_optimizer`
  - If true, restore optimizer state from `resume_checkpoint`.
  - Also settable through `--resume_optimizer`.

- `resume_v3`
  - If true and the checkpoint contains `v3_model`, restore V3 weights from the checkpoint.
  - Defaults to `train_v3`.

## Runtime-Resolved Fields

The trainer writes these into `runs/<run_name>/config.yaml`; users usually should
not put them in source configs.

- `resolved_run_dir`
  - Absolute run directory path.

- `resolved_operation_space`
  - Operation space actually built by the trainer.

- `resolved_operation_dim`
  - Operation dimension actually used by the projector/plus-net.

- `resolved_v3_config`
  - Absolute V3 run config path used to construct the wrapper.

- `resolved_v3_checkpoint`
  - Absolute checkpoint path after resolving an optional `best`/`current` alias.

- `resolved_prediction_mode`
  - Prediction mode actually validated and used.

- `resolved_plus_operator`
  - Plus operator actually validated and used.

- `resolved_resume_step`
  - Checkpoint step loaded when resuming.
