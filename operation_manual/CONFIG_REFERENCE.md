# V5 Config Reference

This document is the source of truth for V5 training config fields. Whenever a
config-related field is added, removed, renamed, or changes meaning in code,
update this file in the same change.

IBP audio pretraining runs in VVI, not a V5 train/adapt mode. Its audio-specific
fields, paper-versus-repo choices and launch environment are documented in the
[VVI InsNotes mel reference](../../variance-versus-invariance/manuals/insnotes_mel_ibp.md#config-reference).

IBI RD-V3 source distillation also runs in VVI, not `src.train` or `src.adapt`.
The opt-in `representation_distillation` fields, target normalization,
teacher/checkpoint checks, shared metrics and resume semantics have one owner:
[RD-V3 config reference](../../variance-versus-invariance/manuals/representation_distillation.md#configuration-reference).

RD source-age transfer uses `configs/ibi/rd_e{001,005,020,050}_*_10k.yaml`.
There are no new FT loss switches: each copies its historical no-V3-loss
protocol, changing only `v3_config`, `v3_checkpoint`, `run_name`, and (K32)
`expanded_checkpoint`. The effective FT config removes source-stage
`representation_distillation`; reconstruction/commitment are the only losses.

`configs/ibi/rd_source_age_campaign.json` is scheduling metadata: `source_run`,
`source_config`, `source_checkpoint_dir` identify the source; `ages` lists
zero-based snapshots; `output_dir` stores the job receipt; each `arms` item has
`epoch`, `task`, `config`, `run_name`, `reference_config` for strict matching.
The SLURM-only dispatcher submits three jobs after each atomic snapshot, never
choosing source ages from OOD results. [Protocol](../research/directions/RQ6_INDUCTIVE_BIAS_PERSISTENCE.md#rd-v3-source-age-transfer-2026-11-21).

## V3-only OOD Fine-tuning

Use `python -m src.finetune_v3 --config ...`, not `src.adapt`, for
`adaptation_mode: v3_only_ood`. This entry point instantiates no addition model,
uses OOD pages, independent images or same/mixed-style triplets, updates encoder/style/decoder and (by default) BN statistics,
and by default freezes all VQ parameters and EMA state. Image-only EMA updates
can be enabled explicitly below. Replay and arithmetic settings
are rejected rather than silently ignored. Resume is currently unsupported;
an existing metrics file is never overwritten.

- `decoder_style_mode`: required, `page_mean` averages raw style across the
  page and broadcasts it to the decoder; `fragment` uses each fragment's own
  style. Both retain raw, unpooled style for the four structure losses.
  This is a V5 override of the loaded V3 architecture option, not a new weight.
- `finetune_input_mode`: default `page`; `same_style_triplet` samples one
  uniform valid ordered `(a,b,a+b)` per loaded page, with values from0 through
  `len(content_symbols)-1` and no overflow. Gather the three images BEFORE
  encoding, yielding `[B,3,C,H,W]`; repeated positions are retained. Labels
  locate crops only: there is no arithmetic model, code prediction or label loss.
  `random_style_triplet` instead samples a uniform valid ordered relation and
  three independent page records from the same OOD split, one per image. This
  reuses the existing OOD palette, not arbitrary RGB synthesis. It requires
  structure weight0 and `decoder_style_mode=fragment`; mixed-style samples
  cannot legitimately use V3's shared-style structure or averaged style.
  A training traversal has as many triplet draws as source OOD pages; draws
  are resampled by seeded DataLoader workers, not a static image-triplet cache.
  `iid_image` samples individual images uniformly with replacement from the
  eligible pool. A seeded sampler supplies exactly `max_steps × batch_size`
  draws. Only images enter the model, with input shape `[B,1,C,H,W]`.
  This mode requires frozen VQ, fragment style, reconstruction weight 1 and
  structure weight 0. The loss is MSE + 0.1 × native commitment. Singleton
  inputs skip the pairwise structure statistics, which require at least two images.
- `finetune_cell_split` is required only with `iid_image`. Use `full` for
  all cells, `checkerboard` for even (style index + content index), or
  `complement` for odd. Index styles by sorted observed OOD names and content
  by `content_symbols`, both from zero. Training and validation use the same
  eligibility mask on separate pages. A capped evaluation subset takes pages
  round-robin across styles. Evaluation batches group eligible images by page for
  I/O with BN in eval mode and each image's own style. Restricted runs skip
  full-page OOD validation visuals. See `training_data_manifest.json` and
  `validation_data_manifest.json` for exact paths and eligible content indices.
  In `adaptation_summary.json`, baseline, best and final `ood_test` cover the
  entire cell grid. `fixed_by_exposure` gives exposed and heldout counts,
  correct counts and accuracy against the frozen initial source mapping.
  Exposure means eligible for optimization. Empty groups have null accuracy.
  `fixed_by_parity` gives even and odd results for matching identical cells
  across runs. `fixed_by_cell` stores counts by style and content index.
  From the 2026-12-23 follow-up, `remapped_by_parity` also stores the
  [code, label] counts, Hungarian accuracy and micro purity pooled over
  each parity, or null if empty. The remapping uses the labels of the
  corresponding evaluation subset and is diagnostic only.
- `finetune_train_images_per_cell` defaults to 0, keeping every eligible image.
  A positive integer requests the matched half-pool for `iid_image` with
  `finetune_cell_split: full`. Each style must have exactly twice this many
  training pages and each page must contain an even number of symbols.
  A private RNG seeded by `finetune_subset_seed` randomly pairs pages of each
  style, then assigns a random half of the symbols to one page and the rest
  to its partner. With 128, this gives 128 images per color and symbol, eight
  per page, 16,384 images total for HexDigits. Both checkerboards and this
  control use the same ordered pages and the same sampler index stream for
  equal training seeds. Validation and test remain unchanged.
  `training_data_manifest.json` adds `images_per_cell`, `subset_seed`,
  `content_indices` for each page and `subset_sha256` over the ordered
  newline-terminated compact JSON rows `[filename,content_indices]`.
- `finetune_structure_loss_weight`: default1, finite and nonnegative. Applied
  to each of content/style/sample/fragment, equivalently their unweighted sum.
  Zero removes their optimization gradients and keeps raw diagnostics except for `iid_image`. Native
  commitment stays0.1; relativity stays15. Complete-page source/OOD health
  losses always use the original reconstruction/structure weights1.
- `finetune_recon_loss_weight`: default1, finite and nonnegative. Multiplies
  observed-input reconstruction MSE in both training and active validation
  loss/checkpoint selection. Does not multiply commitment or arithmetic.
  Source/full-page health retains reconstruction weight1 for comparison across
  arms. The old-hyperparameter control uses3; no new reconstruction branch is added.
- `finetune_update_bn_stats`: defaulttrue, strictly boolean. False sets every
  encoder/decoder BatchNorm module to eval mode immediately before each training
  forward: normalize using source running mean/variance without updating buffers.
  BN affine parameters remain trainable, as do the other encoder/decoder weights;
  this neither removes BN nor disables autograd. Eval always uses eval/no-grad
  regardless of this switch. A runtime guard requires exactly zero BN buffer
  drift in the false arm. Logged fields: `optim_bn_update_stats`,
  `optim_recon_weight`, and the existing `bn_max_abs_drift`.
- `ood_update_codebook`: defaultfalse, strictly boolean. In this entry point,
  true enables the native EMA VQ update on the ONE observed-image training
  forward per batch. This is not an AdamW/codebook-gradient update: VQ parameters
  and project-in/out weights stay outside the optimizer. Only the `ema` backend
  is supported when enabled. Inherit the source model's EMA decay/dead-code
  replacement threshold unchanged (RANK2: .98 /16), so rarely used atoms may
  be replaced, not just smoothly moved. All mapping, validation, test and visual
  calls keep VQ frozen under eval/no-grad. The default wrapper stays frozen;
  the train forward explicitly overrides it. In frozen-operator mode the plus
  prediction reads the CURRENT VQ without updating EMA. Do not confuse this
  with `pred_freeze_codebook:false`, which remains rejected.
  Record `optim_ood_update_codebook`, `codebook_atom_mean_l2_drift`,
  `codebook_atom_max_l2_drift` and `codebook_max_abs_drift`. The last includes
  EMA accumulators/counts and is not an atom-displacement metric. These are
  plotted separately in `vis/codebook_drift.png`; nonzero drift is expected
  only in the opt-in arm. VQ optimizer gradients remain zero in both arms.
- `finetune_triplet_eval_seed`: default7701. Resets a private CPU RNG on every
  validation pass; the same one-triplet-per-page sample is reused. Exact
  page paths, positions and numbers are saved in `validation_triplets.json`.
  Training has its own persistent sampler seeded by `seed`, independent of eval.
  Random-style validation uses a private per-index RNG (`seed + 1009 * index`)
  on the first `val_max_pages` sorted pages, one triple per retained page count.
  Each triple stores three `page_paths`, crop positions, numbers and style IDs.
  Its samples differ from same-page validation, but repeat exactly at every eval.
- `finetune_drop_last`: defaultfalse; true drops an incomplete training page
  or random-triplet batch, guaranteeing constant triplet/image counts.
  This never drops validation/test examples. The matched triplet configs use true.
- `finetune_train_pages_per_style`: default0 (all training pages); a positive
  integer selects exactly this many pages per observed style in `ood_adapt_dir`.
  Supported only for `random_style_triplet`. Each complete page has every symbol
  once, so16 means16 images per color/symbol,128 pages and2048 HEX fragments;
  4 means32 pages and512 fragments;1 means8 pages and128 fragments. With the same
  subset seed,1 is nested in4, which is nested in16. The one-image budget is per
  color/symbol, not per symbol overall (eight colors yield eight images/symbol).
  Insufficient pages in any style is an error. Only the eligible training image
  pool shrinks: draws remain with replacement and traversal length remains the
  original page count (2048 here), preserving12 full170-triplet batches even
  when the selected page pool is smaller than the batch. Validation, test, source
  mappings and BN policy do not change. Saved `training_data_manifest.json`
  records exact paths, color/symbol counts and source manifest checksum.
- `finetune_subset_seed`: default0, nonnegative integer. For triplets a private RNG shuffles
  each style's sorted pages, then takes the requested prefix. The subset is
  fixed for the entire run, reproducible, nested across budgets with the same
  seed. For IID images this seed controls the page pairs and symbol assignment
  above. Neither selection consumes the training sampler's RNG or affects eval data.
- `v3_config`, `v3_checkpoint`, `v3_root`: source model provenance. A strict
  state-dict load verifies compatibility. The effective architecture and
  original-style objective are saved in `v3_effective_config.yaml`: reconstruction
  uses `finetune_recon_loss_weight`, each structure term uses `finetune_structure_loss_weight`, and native commitment
  weight0.1, relativity15, no rank regularization. Frozen-VQ commitment can be
  zero depending on the quantizer; it is still logged and plotted.
- `v3_adaptation_learning_rate`: default1e-4 for all unfrozen parameters.
  `v3_adaptation_weight_decay`: default0.01 (AdamW); no LR scheduler.
- `batch_size` counts input samples per step, i.e. individual images in `iid_image`, pages, same-page triples, or mixed-style triples.
  Full-page configs use32 (512 HEX images); triplet configs use170 (510 images).
  `content_symbols` determines
  `v3_n_fragments` (HEX16); it must match the pretrained architecture.
  `fragment_len`, `num_workers`, `pin_memory`, `dataloader_prefetch_factor`
  retain the page-loader meanings below. `v3_n_fragments` describes the source
  architecture/page vocabulary; actual training input has3 fragments in triplet mode.
- `ood_adapt_dir`: the only optimization stream. `ood_val_dir` determines the
  loss-selected best checkpoint using the ACTIVE objective on matching inputs
  (fixed triplets for triplet mode, eligible images for `iid_image`, complete pages otherwise). `ood_test_dir` / `seen_test_dir` are evaluated
  only before training and at selected-best/final, never for selection.
- `source_mapping_dir`, `mapping_max_pages`, `mapping_batch_size`: current
  source mapping is re-estimated before each evaluation, with balanced labels.
  `source_replay_val_dir`, `source_replay_val_max_pages` enable source health
  diagnostics only, even though these reuse the historical replay field names.
  `source_replay_enabled` and `source_update_codebook` must be false.
  `ood_update_codebook` independently controls image-only EMA as above.
  No source training directory is needed.
- `eval_page_batch_size`, `val_max_pages`, `ood_test_max_pages`,
  `seen_test_max_pages`: unchanged evaluation caps; test cap0 means complete.
  Triplet validation uses one selected triplet from each capped page, with
  `eval_page_batch_size` triplets per loss batch. Recognition/mapping and
  reconstruction visual bundles ALWAYS use complete pages, retaining balanced
  symbol diagnostics. Full-page OOD health is separately logged as `ood_full_page_*`.
  Random-style loss validation uses the same capped page pool but independently
  samples each of the three fragments. Compare full-page health/recognition
  across modes; their sampled triplet validation objectives use different crops.
- `max_steps`: default10000. `eval_interval`: default250, also force step0/1/final.
  `adaptation_visual_interval`: default1000; a visual step also triggers eval.
  Always render baseline, final and the loss-selected best after training.
  `adaptation_visual_max_styles` and `adaptation_visual_foreground_metrics`
  retain their visualization meanings; both source and OOD recon/code-match
  bundles are generated, with no synthetic addition plots.
- `run_name`, `output_root`, `device`, `seed`: standard run settings.
  CLI permits `--config`, `--run_name`, `--max_steps`.
- `resolved_v3_source_config`: original V3 config path before overrides.
  `resolved_v3_config`: effective config path used by this run.
  `resolved_loss_config`: the exact original-style objective.
  Checkpoints contain `v3_model`, optimizer, step, config and validation loss,
  but no `addition_model`. Only `latest.pt` and `best_1.pt` are retained.

The OOD recognition plot uses `[max(0, baseline_val_accuracy - 0.3), 1]`.
Below-range current-map values get red boundary markers rather than disappearing
silently. This axis rule is also applied by the shared adaptation plotter.

## Frozen-Operator Fine-tuning

Use the same `src.finetune_v3` entry with `adaptation_mode: v3_frozen_operator_ood`.
This is an explicit extension of the above recipe, not `src.adapt`'s frozen-BN
recipe. Only same/random-style triplet inputs are supported. Source remains
evaluation-only; encoder/style/decoder and BN follow the same switches as V3-only mode.
The entire teacher/projector and VQ optimizer parameters remain frozen; VQ
EMA state is frozen by default and can follow observed images with
`ood_update_codebook:true`, exactly as in V3-only mode.

- `source_plus_checkpoint`: required in this mode. A pretrained identity-space
  MLP codeRecon (`prediction_mode: content`) checkpoint. Its original V3 checkpoint
  hash and symbol order must match the fine-tuning source. A strict teacher state
  load checks architecture; teacher creation preserves torch CPU/CUDA RNG state.
  Still rejected in `v3_only_ood`; no implicit switch between modes.
- `plus_loss_weight`: default0, finite/nonnegative. Multiplies both arithmetic
  directions; the H21 configs use0.0049 from training-only initial gradient
  calibration. Uses the same-forward quantized a/b/c content, not labels or a
  second training encoder call. A zero weight leaves the V3 gradient unchanged.
- `target_grad_weight`: default1 in this mode, finite/nonnegative. Relative
  multiplier for the c-side direction.0 means pred-only,1 enables both directions
  equally. It is constant: nonzero `target_grad_start_step` or
  `target_grad_warmup_steps` is rejected. Loss is:
  `L_v3 + plus_loss_weight * [MSE(pred_vq, sg(c_vq)) + target_grad_weight * MSE(sg(pred_vq), c_vq)]`.
  `pred_vq = STE_nearest_VQ(frozen_plus(a_vq,b_vq))`; only image targets are used.
  With target weight1 the two scalar MSEs are equal, so their reported sum is
  twice a single MSE, but their disjoint gradients equal those of one MSE with
  neither side detached. No L1 or prediction commitment enters optimization.
- `train_plus_during_adaptation` must be false; `pred_freeze_codebook`, if
  provided, must be true. Nonzero L1, prediction commitment, target-VQ CE,
  AGUSA reconstruction weights or replay remain rejected. Reconstruction is
  each input's own code/style, never a decoded arithmetic prediction.
- Best selection deliberately keeps the baseline's **V3-only validation
  objective**. `val_combined_objective` additionally reports V3+arithmetic, but
  neither it nor accuracy selects a checkpoint. Validation arithmetic uses the
  same fixed random-style triplets (128 with the formal configs), with current
  source mapping refreshed every eval. LMCA evaluates the full136 HEX pairs.
- `resolved_teacher` saves teacher path/hash/step/mode/dimensions and original
  teacher eval scores. Checkpoints additionally store its frozen `addition_model`.
  Drift/grad guards enforce zero teacher changes and zero VQ changes when
  `ood_update_codebook:false`. With image EMA enabled, a formerly perfect teacher
  need not remain perfect on shifted/replaced atoms; track LMCA and recognition.
  Encoder gradient norms
  for V3 and weighted arithmetic are sampled at logged training steps; calibration
  fixes the initial scale only, not a per-step cap or adaptive schedule.

All previous visualization intervals and source/OOD health remain. Addition
accuracy/LMCA are plotted in `adaptation_curves.png`, raw/weighted arithmetic
and gradient ratios in `loss_curves.png`. The visual bundle also shows arithmetic
on fixed same-style example pages; these illustration triples are distinct from
the random-style training/validation metric inputs. No arithmetic updates the
decoder directly; the existing self-reconstruction continues to train it.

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
  - May be `null` only when `v3_init_mode: random`.

- `v3_init_mode`
  - `checkpoint`: rebuild V3 from `v3_config` and load `v3_checkpoint`.
  - `random`: rebuild the architecture from `v3_config` without loading weights.
  - Random initialization requires `train_v3: true` and is used by SDJ-VQ+.
  - Defaults to `checkpoint`.

- `content_dim`
  - Expected V3 content embedding dimension.
  - Must match `d_emb_c` in the V3 config; current uppercase V3 uses `512`.

## Joint V3 Training

- `train_v3`
  - If `false`, V3 is frozen and only the addition/projector modules train.
  - If `true`, V3 parameters are trainable and saved in V5 checkpoints.
  - Requires `train_input_mode: v3_page_only`, `v3_page_sync`, or
    `v3_page_plus_triplet`; fixed cached V3 codes cannot move with V3.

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
  - Weight on the full original V3 loss in either V3 page training mode.
  - The full V3 loss includes reconstruction, content, style, sample, fragment, and commit terms from the pretrained V3 config.
  - Defaults to `0.0` if omitted.

- `triplet_self_recon_loss_weight`
  - Weight on direct self-reconstruction of the observed addition triplet:
    `decode(vq(encoder(x_i).content), encoder(x_i).style) -> x_i` for each
    `i in {a,b,c}`.
  - It never decodes the plus-net prediction. Gradients update the V3 content
    path, style path, and decoder; the codebook and plus-net obey their own
    freeze settings.
  - In `src.train`, a positive value requires
    `train_input_mode: v3_page_plus_triplet` and `train_v3: true`. In AGUSA it
    requires `adaptation_mode: pred_only` or `bifoa`. Default `0.0` exactly
  preserves previous runs.

- `triplet_v3_structure_loss_weight`
  - AGUSA-only weight on the original V3 structure sum evaluated on each
    sampled same-style arithmetic triplet: `content_loss + style_loss +
    sample_loss + fragment_loss`.
  - Each `(a,b,c)` is treated as one three-fragment V3 sample. No labels enter
    the loss. This is a local regularizer, not a replacement for the full
    26-fragment source-page V3 loss.
  - It updates raw/STE content and style encoder paths. It does not add
    reconstruction or commitment loss; decoder updates still come from
    `triplet_self_recon_loss_weight`, and codebook/plus freezing is unchanged.
  - Default `0.0`; a conservative first treatment uses `0.1`.

- `v3_lr_scheduler`
  - `none` or `exponential_decay` for the V3 optimizer group only.
  - The addition learning rate remains constant under this scheduler.

- `v3_lr_decay_factor`, `v3_lr_decay_epochs`, `v3_lr_decay_min_factor`
  - Exponential V3 schedule parameters. At epoch `e`, the factor is
    `max(min_factor, decay_factor ** (e / decay_epochs))` after warmup.
  - SDJ-VQ+ copies the original V3 values `.98`, `20`, and `.02`.

- `v3_lr_warmup_epochs`, `v3_lr_warmup_factor`
  - Optional V3-only warmup duration and factor. A zero duration disables it.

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

- `content_symbols`
  - Ordered one-character vocabulary used in page filenames and integer-to-symbol mapping.
  - Defaults to `ABCDEFGHIJKLMNOPQRSTUVWXYZ` for historical uppercase runs.
  - HEX V2 uses `0123456789abcdef`; therefore labels and arithmetic values are `0..15`.
  - `src.adapt` uses this same ordering for page loading, source mappings,
    confusion matrices, and recognition diagnostics; omit it only for legacy A-Z runs.
  - Every page filename must contain exactly one permutation of this vocabulary before the final `_<style>.png` suffix.

- `addition_dataset_manifest`
  - Optional manifest-backed definition of the arithmetic dataset and immutable source pages.
  - When set, the trainer validates the alphabet, complete ordered triplet table, source train/eval directories, and source manifest SHA256 before loading a checkpoint or training.
  - `HexAdditionV2` is a zero-copy view over `HexDigitsV2`: image operands are sampled from source pages at runtime rather than duplicating pixels.

- `letter_train_dir`
  - Path to source symbol-page train images (historically uppercase; HEX is also supported).
  - Used for train triplet sampling and V3 code-to-letter mapping.

- `letter_eval_dir`
  - Path to source symbol-page eval/test images.
  - Used for eval triplets.

- `letter_val_dir`
  - Optional path to same-style uppercase validation pages for V3 page-sync eval.
  - If omitted, `letter_eval_dir` is used for V3 page-sync eval.

- `number_min`
  - Minimum integer included in the addition universe.
  - Current experiments use `0`.

- `number_max`
  - Maximum integer included in the addition universe.
  - Uppercase addition uses `20` (A-U); HEX no-carry addition uses `15`.

- `fragment_len`
  - Image fragment width expected by the selected V3 loader/model.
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
  - `v3_page_only`: run only the original same-style 26-fragment V3 objective.
    No plus-net or addition iterator is constructed. This is the strict V3
    health/parity control.
  - `v3_page_sync`: train from same-style V3 page samples, then gather addition triples from within each page.
  - `v3_page_plus_triplet`: use two independent loaders per optimizer step. The
    V3 loader supplies same-style 26-fragment pages for the original V3 loss;
    the addition loader supplies independently styled triplets from the same
    seen-style palette. Addition quantization is codebook-frozen and its encoder
    forward does not update BN running statistics.
  - `fixed_v3_codes` is faster and useful for plus-net overfit/capacity sweeps, but it is incompatible with `train_v3: true`.
  - The three page modes are the valid modes for `train_v3: true`.

- `addition_supervision_mode`
  - `perceptual_vq` (default): addition inputs and hard-CE targets come from the
    VQ assignments of the observed images. This is the label-free training path.
  - `canonical_label_codes`: AOST-only supervised oracle mode. Numeric labels
    are mapped through a Hungarian canonical table for both input atoms and the
    target atom. It requires `train_input_mode: fixed_v3_codes`,
    `prediction_mode: code_logits`, and `train_v3: false`.
  - `canonical_label_codes` must never be used as evidence for a label-free
    method or while updating V3. Joint AOST arms use `perceptual_vq`.

- `v3_page_record_order`
  - `sorted` uses lexicographically sorted page paths and remains the default.
  - `filesystem` preserves Python `glob` order, matching the historical VVI
    uppercase loader. Required by `loader_rng_mode: vvi_exact`.

- `loader_rng_mode`
  - `legacy_shared`: preserve the historical V5 behavior where loaders consume
    the global Torch RNG.
  - `isolated`: give page, addition, and diagnostic loaders separate generators.
  - `vvi_exact`: keep V3 train-page shuffling, once-per-epoch validation, and VQ
    sampling on VVI's original shared global Torch RNG; isolate all addition RNG,
    restore RNG after plus-net initialization, and disable persistent V3 workers.
    This preserves the exact loader-to-VQ random-number consumption order.

- `deterministic_algorithms`
  - Enforce deterministic PyTorch/CUDA kernels and deterministic cuBLAS
    workspaces. Defaults to `false`; the RQ3 exact-parity arms set it to `true`.
  - Unsupported nondeterministic operations fail loudly during smoke testing.

- `v3_optimizer_group_first`
  - Put the V3 AdamW parameter group before the addition group. Defaults to
    `false` for compatibility with older joint checkpoints.
  - Set it to `true` with `loader_rng_mode: vvi_exact`, so a joint arm executes
    the V3 optimizer group in the same order as its V3-only health control before
    arithmetic encoder gradients are enabled.

- `train_v3_page_eval`
  - Whether each metrics cycle also evaluates the deterministic training-page
    loader. Defaults to `true`.
  - Set `false` for VVI-exact runs: original VVI consumes one validation-page
    iterator per epoch, not an additional training-page evaluation iterator.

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
  - For either V3 page mode, this is the number of 26-fragment pages.

- `addition_batch_size`
  - Addition-triplet batch size for `v3_page_plus_triplet`.
  - Defaults to `128` and is independent of the V3 page `batch_size`.

- `train_triplet_drop_last`
  - Default `false` preserves historical training batches, including a short tail.
  - Set `true` to discard incomplete training triplet batches. Supported in
    `image` and for the addition stream of `v3_page_plus_triplet` only; other
    modes reject this setting rather than silently ignoring it.
  - Does not change V3 page batches or evaluation: all evaluation samples remain.
  - Training reshuffles each epoch. For 136 HEX pairs and batch 64, each epoch
    yields two batches of exactly 64; the remaining 8 pairs are skipped for that
    epoch only, not permanently removed from the training population.
  - Raises an error if the dataset is smaller than one full training batch.

- `eval_batch_size`
  - Batch size for eval, V3 mapping estimation, PCA fitting, and fixed-code precompute.
  - Defaults to `batch_size` if omitted.

- `eval_v3_reconstruction`
  - Whether image-mode training recomputes frozen V3 self-reconstruction during every evaluation cycle.
  - Defaults to `true` for historical compatibility. Frozen-encoder operator-only runs may set it to `false` after a smoke reconstruction check because the value cannot change.

- `eval_image_triplets_per_pair`
  - Number of deterministic perceptual image triplets evaluated for every
    arithmetic construction `(a,b,c)` in both train and eval addition plots.
  - Default `1` preserves historical runs. AOST uses `16`: each operand cycles
    across all eight seen styles twice and switches page on the second cycle.
    Thus every valid heatmap cell averages 16 distinct image triplets instead
    of reporting one binary trial.
  - This changes evaluation only; it does not duplicate training samples or
    affect LMCA, which evaluates the symbolic majority-code table directly.

- `v3_eval_batch_size`
  - Batch size for V3 page-sync loss evaluation.
  - Defaults to `batch_size` if omitted.

- `v3_eval_max_batches`
  - Optional cap on V3 page-sync eval batches per metrics row.
  - `0` means evaluate the full page loader.

- `train_v3_eval_max_batches`, `eval_v3_eval_max_batches`
  - Optional separate caps for deterministic V3 train-page and validation-page
    loss evaluation. Each falls back to `v3_eval_max_batches`.
  - This allows a cheap train-loss sample while retaining a full validation
    objective for checkpoint selection.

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

- `report_first_step`
  - Controls the extra first-step evaluation/checkpoint row. Defaults to `true`.
  - VVI-exact runs set it to `false`, because an extra validation iterator at
    step 1 would alter the shared VVI page-stream RNG before epoch 2.

- `learning_rate`
  - Learning rate for addition model parameters.
  - Also used as V3 LR fallback if `v3_learning_rate` is omitted.

- `weight_decay`
  - AdamW weight decay for addition model parameters.

- `save_top_k`
  - Number of best checkpoints to keep as `best_<rank>.pt`, ranked by eval loss.
  - Current artifact policy prefers `1`.

- `checkpoint_selection_metric`
  - Key stored under checkpoint `eval_metrics` and minimized by `best_1.pt`.
  - Defaults to `loss` for historical addition runs.
  - SDJ-VQ+ uses `joint_selection_loss`, the combined label-free addition,
    target-direction, and weighted V3 validation objective.
  - Matched pretrained RQ3 arms use `v3_total_loss`, so control and joint
    checkpoints are selected by the same label-free V3 validation objective.
  - AOST oracle-teacher pretraining uses `canonical_table_ce`.

## Addition Model

- `addition_init_checkpoint`
  - Optional V5 checkpoint used to initialize only `addition_model` weights.
  - It does not inherit source step, optimizer, scheduler, or V3 state and is
    therefore distinct from `resume_checkpoint`.
  - The resolved path, SHA256, and source step are copied into `config.yaml`.
  - Also settable through `--addition_init_checkpoint`, which lets dependent
    SLURM jobs consume a dynamically named oracle-teacher run.

- `train_addition_model`
  - Whether addition/projector parameters are trainable. Defaults to `true`.
  - When `false`, `addition_init_checkpoint` is required, the module stays in
    eval mode, and its parameters are excluded from the optimizer. Gradients
    may still pass through the frozen operator into its V3 input tensors.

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
  - `fixed_random`: **projCodeRecon**. Freeze a Gaussian matrix `S` of shape
    `[content_dim, operation_dim]`; quantize raw encoder `zS` against `E S`,
    where `E` is the original frozen V3 codebook. Inputs, prediction VQ, MSE,
    and commitment all live in `operation_dim`. No 512D inverse projection or
    512D loss is used. Image diagnostics retrieve the original atom by ID.
    Currently requires frozen V3/codebook, `image` input, `content` prediction,
    perceptual supervision, and zero CE/reconstruction/target-gradient weights.
    Unlike PCA/learned, this changes the image-side nearest-code assignments too.
  - Also settable through `--operation_space`.

- `operation_dim`
  - Dimension of the operation space.
  - For `identity`, should match `content_dim`.
  - For `native_vq`, must exactly match the loaded V3 codebook dimension.
  - For `pca` or `learned`, this is the bottleneck dimension.
  - For `fixed_random`, must satisfy `0 < operation_dim < content_dim`; use `8`
    in the initial HEX experiment. Source native-VQ width must equal `content_dim`.
  - Also settable through `--operation_dim`.

`native_vq` is distinct from fitting another downstream PCA projector: indices
select D-dimensional atoms directly, low-dimensional predictions are requantized
against those atoms with STE, and only then lifted through V3's projection for
image decoding. When the V3 config sets `freeze_vq_projection: true`, V5 joint
training also keeps `project_in` and `project_out` frozen so addition gradients
cannot evade the compact interface by rotating it.

- `random_projection_seed`
  - Used only by `operation_space: fixed_random`; default `0`.
  - Independent CPU RNG initializes `S_ij ~ N(0, 1/content_dim)`, without
    changing the training RNG. No bias, centering, whitening, or normalization.
    This preserves expected per-coordinate squared distances (MSE scale),
    not total squared Euclidean norm.
  - `S` is a non-trainable buffer `addition_model.projector.matrix`, saved in
    best/latest checkpoints. Resume restores it even if the seed is changed;
    projected mappings are then refreshed from that restored matrix.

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
  - By default both directions use the configured prediction MSE/L1 weights;
    the target direction can override them with the two fields below.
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

- `target_grad_mse_loss_weight`, `target_grad_l1_loss_weight`
  - Optional MSE/L1 coefficients inside only the separated `c` target branch.
  - If omitted, they inherit `plus_loss_weight` and `plus_l1_loss_weight`.
  - This permits hard-CE prediction (`plus_loss_weight: 0`) together with a
    latent MSE+L1 target gradient, as used by SDJ-VQ+.

- `arithmetic_encoder_grad_scale`
  - Maximum multiplier for gradients from arithmetic branches into V3;
    forward values and gradients into the plus-net remain unchanged.
  - Applies to both `a/b` prediction paths and the separated `c` target path.
  - Without a ratio cap, this is applied directly at the `a/b/c` content tensors.
  - With `arithmetic_encoder_max_grad_ratio > 0`, it becomes a ceiling on the
    dynamically selected encoder multiplier.
  - Must be in `[0,1]`; default `1` preserves historical behavior.

- `arithmetic_encoder_grad_start_step`, `arithmetic_encoder_grad_warmup_steps`
  - Keep arithmetic-to-V3 gradients at zero through `start_step`, then linearly
    raise the allowed scale to `arithmetic_encoder_grad_scale` over the warmup.
  - The addition model still receives full training gradients during this wait.

- `arithmetic_encoder_max_grad_ratio`
  - When positive, performs separate V3 and arithmetic backward passes and caps
    the applied arithmetic encoder norm to this fraction of the current V3
    encoder gradient norm.
  - Only encoder gradients are scaled; plus-net gradients remain full strength.
  - `0` disables ratio control. Currently supported for
    `train_input_mode: v3_page_plus_triplet`.

- `raw_plus_loss_weight`
  - Weight on raw-output MSE before final VQ snapping.
  - Only applied when `pred_raw.shape == target_vq.shape`.
  - Defaults to `0.0`.

- `pred_commit_loss_weight`
  - Weight on prediction commitment loss.
  - For content prediction, this pulls `pred_raw` toward its nearest hard VQ code.
  - Loss form: `MSE(pred_raw, nearest_code.detach())`.
  - Adaptation defaults to `0.0` for backward compatibility. A positive value
    requires `embedding_distance`, a native `content` teacher, and `pred_only`
    or `bifoa`. It is an absolute coefficient, not multiplied by
    `plus_loss_weight` again: `.001` preserves codeRecon's `.1` commitment/MSE
    ratio when prediction MSE has weight `.01`.
  - With a frozen teacher it updates the `a/b` encoder paths, not `c` or VQ.
    Metrics are `optim_pred_commit_loss`, `optim_weighted_pred_commit_loss`,
    `val_pred_commit_loss`, and `val_weighted_pred_commit_loss`. Weighted
    commitment is included once inside arithmetic and validation objective.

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

- `canonical_code_mapping_path`
  - Path to the AOST Hungarian label-to-code bijection JSON.
  - In `canonical_label_codes` mode it defines the supervised oracle inputs and
    targets. In `perceptual_vq` joint runs it is read only for CATA diagnostics
    and never participates in the training loss.
  - The loader verifies a complete code/label bijection and, when available,
    checks the source V3 checkpoint SHA256.

- `canonical_mapping_auto_generate`
  - If `true` and `canonical_code_mapping_path` does not exist, encode source
    pages with the configured V3 and create the Hungarian mapping.
  - AOST teacher pretraining enables this; dependent joint jobs require the
    already generated file and set it to `false`.

- `canonical_mapping_dir`, `canonical_mapping_max_pages`
  - Source page directory and maximum page count used to build the Hungarian
    code-by-label contingency table.
  - AOST uses source `train` pages, not held-out test labels.

- `canonical_gate_required`
  - Enables the AOST oracle-teacher early-stop/failure gate.
  - Only valid with `addition_supervision_mode: canonical_label_codes`.
  - Smoke jobs may disable it with `--no-canonical_gate_required`.

- `canonical_gate_accuracy`, `canonical_gate_min_target_probability`
  - Required CATA and worst-pair target probability. AOST uses `1.0` and `.99`.

- `canonical_gate_patience`
  - Number of consecutive evaluations that must meet both canonical gate
    thresholds. If the gate is still unmet at `max_steps`, training exits with
    a nonzero status so dependent SLURM jobs remain blocked.

- `mapping_max_pages`
  - Max train pages used to estimate the diagnostic V3 code-to-letter mapping.
  - If the V3 encoder or either codebook update path is trainable, this mapping
    is recomputed before every evaluation. The current mapping is used for
    unqualified `number_accuracy`, heatmaps, and confusion plots.
  - It must not be used as a training target in label-free experiments.

- `record_v3_baseline`
  - If `true`, compute and save `v3_diagnostics_step_0.json` before the first
    optimizer update and use those assignments as the agreement reference.
  - This avoids treating the first post-update diagnostic as the baseline.

- `v3_diag_interval`
  - For `train_v3: true`, controls how often expensive V3 diagnostics are recomputed.
  - The trainer still runs diagnostics at the first evaluated step after start/resume and at `max_steps`.
  - Non-diagnostic eval rows keep the same CSV columns and leave V3 diagnostic fields empty.
  - Defaults to `eval_interval` if omitted.

- `v3_diag_max_pages`
  - Max train pages used for V3 diagnostics such as one-to-one mapping, style leakage, and codebook drift.
  - Defaults to `mapping_max_pages` if omitted.

- `v3_diag_dir`
  - Page directory for representation diagnostics. Defaults to
    `letter_eval_dir`; formal SDJ-VQ+ uses held-out seen-style test pages.

- `v3_diag_number_min`, `v3_diag_number_max`
  - Inclusive label range for purity diagnostics. Defaults to A-Z (`0..25`)
    even when arithmetic itself is restricted to A-U.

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

- `v3_diag_oracle_one_to_one_accuracy`
  - Hungarian maximum matching accuracy on the held-out code-by-letter
    contingency table. It is the primary SDJ-VQ+ representation diagnostic.

- `v3_diag_macro_atom_purity`, `v3_diag_codebook_purity`
  - Unweighted active-atom purity and usage-weighted code-to-letter purity.

- `v3_diag_active_codes`, `v3_diag_usage_perplexity`,
  `v3_diag_dominant_label_coverage`
  - Code utilization, effective code count, and number of distinct labels that
    dominate at least one active code.

- `v3_diag_assignment_agreement`
  - Fraction of fixed held-out fragments whose current atom index equals their
    atom index at the first diagnostic step. This tracks identity remapping and
    is distinct from permutation-invariant Hungarian one-to-one accuracy.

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

- `optim_addition_max_abs_drift`
  - Maximum absolute parameter/buffer change from the run-start addition model.
  - Must remain exactly zero in frozen Teacher-A and HCFO-JT arms.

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

- `optim_v3_encoder_grad_norm`, `optim_prediction_encoder_grad_norm`,
  `optim_target_encoder_grad_norm`, `optim_arithmetic_encoder_grad_norm`
  - Component gradient norms on the V3 encoder, measured on metrics steps
    before the combined backward pass.

- `optim_arithmetic_to_v3_encoder_grad_ratio`
  - Ratio between applied arithmetic and weighted V3 encoder gradient norms.
  - Under ratio control this value is bounded by
    `optim_arithmetic_encoder_max_grad_ratio`.

- `optim_raw_arithmetic_encoder_grad_norm`,
  `optim_raw_arithmetic_to_v3_encoder_grad_ratio`
  - Arithmetic encoder norm and ratio before dynamic scaling. These reveal how
    much pressure the cap removed.

- `optim_arithmetic_encoder_grad_scale`
  - Effective multiplier applied on the current step.

- `optim_arithmetic_encoder_grad_scale_ceiling`,
  `optim_arithmetic_encoder_max_grad_ratio`
  - Scheduled scale ceiling and configured ratio cap for the current run.

- `optim_addition_lr`, `optim_v3_lr`
  - Current learning rates for the two optimizer parameter groups.

- `epoch`, `completed_epochs`
  - Epoch counters derived from the V3 page loader length. They are mainly
    meaningful for page-based training modes.

- `canonical_table_accuracy`, `canonical_table_ce`
  - CATA and CE evaluated on all 231 Hungarian-canonical A-U ordered pairs.
  - CATA is an oracle diagnostic; it uses the label-derived mapping and never
    selects or trains a label-free joint checkpoint.

- `canonical_table_min_target_probability`, `canonical_table_min_logit_margin`,
  `canonical_table_count`
  - Worst-pair confidence, worst correct-vs-best-other logit margin, and number
  of canonical pairs evaluated. A perfect AOST table has count `231`.

- `train_label_majority_code_accuracy`, `eval_label_majority_code_accuracy`
  - Label-Majority-Code Arithmetic Accuracy (LMCA). Replaces `a/b/c` image
    encodings with their freshly estimated current label-majority VQ atoms and
    tests whether the operator predicts the target majority atom.
  - This labelled ideal-encoder diagnostic is evaluated for every addition run;
    it never enters the loss or checkpoint-selection objective.
- Matching `train_*` / `eval_*` fields ending in
  `label_majority_code_correct_count`, `label_majority_code_count`,
  `label_majority_code_mapped_count`, or
  `label_majority_code_missing_mapping_count`
  - LMCA numerator, total denominator, mapping-covered triplets, and triplets
    counted wrong because at least one label had no observed majority code.

- `mlccr_21`, `mlccr_26`
  - Majority Label-Code Consistency Rate for A-U and A-Z. A label is healthy
    only if `label -> majority code -> majority label` returns to that label.
  - Missing majority codes and round-trip mismatches remain in the fixed 21/26
    denominators. MLCCR is evaluated for addition and V3-only runs alike.
- `mlccr_{21,26}_healthy_label_count`,
  `mlccr_{21,26}_missing_majority_code_count`,
  `mlccr_{21,26}_roundtrip_mismatch_count`, `mlccr_{21,26}_label_count`
  - MLCCR numerator, failure breakdown, and fixed denominator.
- Mapping JSON fields `label_sample_counts`, `label_samples_balanced`
  - Audit the diagnostic sample balance. Mapping estimation aborts unless all
    26 labels contribute exactly the same number of image fragments.

- `train_joint_selection_loss`, `eval_joint_selection_loss`
  - Combined label-free objectives used to compare and select SDJ-VQ+
    checkpoints. `best_1.pt` minimizes the eval value when configured.

## AGUSA Adaptation

These keys are consumed by the separate `python -m src.adapt` entry point. AGUSA
means Arithmetic-Guided Unseen-Style Adaptation. BiFOA uses a pretrained
arithmetic operator on unseen-style pages. Source-Replay Joint BiFOA
(SRJ-BiFOA) additionally optimizes the original V3 objective on source-style
pages during every adaptation step.

- `adaptation_mode`
  - `zero_shot`: evaluate the frozen source model without optimization.
  - `recon_only`: update the permitted encoder parameters through a frozen-decoder reconstruction objective.
  - `triplet_recon_only`: optimize sampled OOD `a/b/c` self-reconstruction
    together with optional source replay, while requiring all arithmetic loss
    weights to be zero. The frozen plus-net is still evaluated for diagnostics.
  - `pred_only`: update the encoder with only the prediction-direction arithmetic loss.
  - `bifoa`: update the encoder with separated prediction- and target-direction arithmetic losses.

- `adaptation_prediction_loss`
  - Selects the arithmetic prediction objective used by AGUSA adaptation.
  - `embedding_distance` (default) compares the hard/STE predicted content atom
    with the observed target atom using the configured MSE/L1 directions.
  - Native codeRecon teachers use a continuous content prediction followed by
    nearest-source-VQ with identity STE, not code-logit softmax/CE. Set
    `target_grad_weight: 1`, start/warmup `0/0`, MSE positive and L1/CE zero to
    open both prediction and target paths from step 1. The two detached-direction
    losses then have the same gradients as one non-detached MSE; their summed
    logged scalar is twice that MSE. Validation scores prediction distance once
    (plus active commitment/reconstruction/structure terms), as in older runs.
  - `target_vq_ce` applies cross-entropy to the frozen Teacher-A code logits
    using the observed target image's current VQ index `k_c`. It requires a
    `code_logits` teacher, `adaptation_mode: pred_only`, and zero
    `plus_loss_weight`, `plus_l1_loss_weight`, and `target_grad_weight`.
  - `target_vq_ce` updates the `a/b` encoder paths through frozen plus-net
    logits. The discrete `k_c` target has no gradient, so this mode does not
    update the `c` encoder path.

- `target_vq_ce_loss_weight`
  - Multiplier on raw target-VQ cross-entropy when
    `adaptation_prediction_loss: target_vq_ce`; it must be positive there and
    zero for `embedding_distance`.
  - The raw CE and its weighted optimizer contribution are logged separately.

- `source_plus_checkpoint`
  - Checkpoint for the pretrained source-style addition teacher.
  - Must match the loaded V3 content dimension, operation space, prediction mode,
    and plus-net architecture. The adaptation entry freezes it completely.

- `source_mapping_dir`
  - Seen-style page directory used to estimate code-to-letter evaluation mappings.
  - The run-start mapping is retained as an explicit fixed reference, while the
    current source mapping is recomputed at every adaptation evaluation and for
    final/best checkpoints. Neither mapping enters adaptation loss.
  - Mapping labels follow `content_symbols`; the historical JSON key
    `code_to_letter` remains an alias of the generic `code_to_symbol`.

- `seen_test_dir`
  - Seen-style held-out pages used to measure source-domain retention before and
    after adaptation.

- `ood_adapt_dir`, `ood_val_dir`, `ood_test_dir`
  - Disjoint unseen-style page splits.
  - `adapt` supplies optimization batches, `val` supplies model-selection and
    diagnostic curves, and `test` is read only at step 0 and the final checkpoint.

- `adaptation_visual_enabled`
  - Enables the checkpoint-level OOD visual bundle. Default `true`.
  - The bundle contains reconstruction examples, addition examples, and
    current/fixed-mapping code-match matrices.

- `adaptation_visual_interval`
  - Training-step interval for periodic bundles; default `2000`.
  - The adaptation loop is step-based, so filenames use
    `step_00002000`, not epoch numbers. The final step is always rendered even
    when it is not divisible by the interval. Set `0` to disable periodic
    bundles while retaining baseline and best-checkpoint bundles.

- `adaptation_visual_data_dir`
  - Optional page directory used only for examples and code-match figures.
    It defaults to `ood_val_dir`; formal runs should not point it at OOD test.

- `adaptation_visual_num_addition_examples`
  - Number of deterministic same-style OOD addition rows in each addition
    example grid. Default `8`.

- `adaptation_visual_max_styles`
  - Maximum number of OOD styles shown in each reconstruction grid. Default
    `8`; one deterministic page per style is used.

- `adaptation_visual_sample_seed`
  - Seed for the fixed arithmetic examples. Default `20260924`, so baseline,
    periodic, and best grids are directly comparable.

- `adaptation_visual_foreground_metrics`
  - Default `false`. When enabled, reuse VVI's observed-input foreground-color
    protocol on the fixed reconstruction example pages; requires the upstream
    `utils.foreground_color` module. No additional encoder/decoder forward.
  - Writes `foreground_color` (overall/per-style RGB MAE, chroma RMSE, valid
    counts, mask fraction and out-of-range fraction) into `ood_visuals_*.json`,
    and `vis/ood_foreground_color_curves.png`. Baseline/periodic examples form
    the curves; stars show the label-free selected best checkpoint.
  - Diagnostic only: no clean images, masks, digit/style labels enter the loss.
    These fixed-page estimates are not full-validation metrics and do not select
    checkpoints. See `evaluation.md` for the input-derived mask definition.

The baseline bundle is written before any optimizer update. Periodic bundles
are written after the corresponding evaluation, and the label-free selected
`best_1.pt` receives a separate `best_step_*` bundle. Code-match titles
report `trace(confusion) / sum(confusion)`; a perfectly diagonal matrix is
`1.0`.
- `mapping_batch_size`
  - Batch size used to estimate initial and current source code-to-letter mappings.

- `mapping_max_pages`
  - Maximum seen-style pages used for each source mapping estimate. `0` uses all pages.

- `val_max_pages`
  - Optional cap on OOD validation pages per periodic evaluation. `0` uses all pages.

- `ood_test_max_pages`
  - Optional OOD test cap for infrastructure smoke runs. Formal runs use `0` so
    the baseline and final evaluation both cover the isolated full test split.

- `seen_test_max_pages`
  - Optional cap on seen-style retention pages. Formal runs use `0` for all pages.

- `eval_page_batch_size`
  - Page batch size for OOD/seen recognition evaluation in `src.adapt`.

- `encoder_learning_rate`, `encoder_weight_decay`
  - Legacy/default AdamW settings for adaptation. They remain the fallback when
    the more explicit `v3_adaptation_*` fields are absent.

- `source_replay_enabled`
  - Enables the second, source-style page stream and the full original V3 loss.
  - `false` removes source optimization and its train-mode BN updates. OOD BN
    statistics remain frozen. The source weight and training path are inactive.
  - Source mapping and retention evaluation are still permitted and never
    contribute gradients or BN updates.

- `source_replay_train_dir`, `source_replay_val_dir`
  - Same-style source page splits used for the V3 optimization anchor and its
    held-out health diagnostics. OOD pages never enter the source V3 objective.
  - Providing `source_replay_val_dir` enables source recognition, reconstruction,
    full V3 loss and assignment diagnostics even when replay is disabled. These
    are eval-only at baseline, periodic eval, best and final checkpoints in
    training modes. Zero-shot records source recognition only. They do not enter
    checkpoint selection. Omit the path to skip these diagnostics.

- `source_replay_batch_size`, `source_replay_eval_batch_size`
  - Page batch sizes for source optimization and validation. Each page contains
    `v3_n_fragments` same-style fragments (26 uppercase or 16 HEX).

- `source_replay_val_max_pages`
  - Maximum deterministic source validation pages used for V3 loss, recognition,
    code usage, and assignment-agreement diagnostics. `0` uses all pages.

- `source_v3_loss_weight`
  - Multiplier on the complete original V3 loss before it is combined with the
    OOD arithmetic objective. Initial SRJ-BiFOA pilots compare `30` and `100`.
  - Ignored when `source_replay_enabled: false`; weighted source loss is logged
    as zero, and unavailable source TRAIN-batch loss components are null.

- `v3_adaptation_scope`
  - `full_v3`: optimize encoder, VQ projection parameters, decoder, and style path.
  - `encoder`: optimize the entire encoder; decoder parameters remain fixed.
  - `content_path`: optimize only the shared visual trunk and content head. This
    is the legacy BiFOA scope and the default for old configs.

- `v3_adaptation_learning_rate`, `v3_adaptation_weight_decay`
  - AdamW settings for the V3 parameter group selected by
    `v3_adaptation_scope`.
  - The learning rate applies to all selected V3 parameters unless the decoder
    override below is present. Encoder/style head rates remain unchanged by it.

- `decoder_adaptation_learning_rate`
  - Optional positive, finite AdamW LR for trainable `v3.model.decoder`
    parameters only. Their weight decay remains `v3_adaptation_weight_decay`.
  - Omitted/null preserves the historical single V3 optimizer group and its
    checkpoint compatibility. An explicit value splits decoder parameters into
    a disjoint group and is rejected if the decoder is frozen by the scope.
  - Use the same group layout when resuming optimizer state; an old single-group
    checkpoint cannot be loaded into a split-group optimizer unchanged.
  - CLI override: `--decoder_adaptation_learning_rate`. Actual rates are logged
    as `optim_encoder_lr` and `optim_decoder_lr` (null for a frozen decoder).

- `train_plus_during_adaptation`
  - Whether the pretrained plus-net is optimized during adaptation. The first
    SRJ-BiFOA pair keeps it `false` to isolate source-anchor strength.

- `plus_adaptation_learning_rate`, `plus_adaptation_weight_decay`
  - AdamW settings for the plus parameter group when it is trainable.

- `source_update_codebook`
  - Allows source-page quantization to update the V3 EMA codebook. The initial
    full-V3 SRJ runs set this to `true`.

- `ood_update_codebook`
  - Allows OOD image/prediction quantization to update the same V3 EMA codebook.
    The first SRJ pair sets this to `false`; source pages are the only dictionary
    anchor and update source.

- `ood_codebook_update_start_step`, `ood_codebook_update_interval`
  - Optional schedule for sparse OOD codebook updates when
    `ood_update_codebook: true`.

- `ood_codebook_ema_update_weight`
  - Per-call EMA weight for scheduled OOD codebook updates. A cautious future
    ablation starts at `.01`.

- `ood_self_recon_loss_weight`
  - Weight on OOD self-reconstruction from each fragment's own hard content
    atom and detached style embedding. All 26 page fragments contribute.
  - The decoder is temporarily frozen on this OOD branch, so the loss updates
    the content encoder path but not the decoder, style path, plus-net, or
    codebook. Default `0.0` preserves historical adaptation behavior.

- `predicted_image_recon_loss_weight`
  - Weight on operation-conditioned reconstruction. The hard/STE arithmetic
    prediction is decoded with the detached observed target style and compared
    with the sampled target image `x_c`.
  - This branch updates only the `a/b` content path through the frozen plus-net
    and frozen-for-OOD decoder. It does not update `c` content, style, decoder,
    plus-net, or OOD codebook. Default `0.0`.

- `triplet_self_recon_loss_weight`
  - AGUSA uses the same direct triplet reconstruction defined under Joint V3
    Training. Unlike `ood_self_recon_loss_weight`, it reconstructs only sampled
    `a/b/c`, does not detach style, and does not freeze the decoder on this
    branch. Unlike `predicted_image_recon_loss_weight`, it never uses
    `pred_vq`.
  - A pure matched reconstruction control uses
    `adaptation_mode: triplet_recon_only`; this requires a positive triplet
    reconstruction weight, a frozen plus-net, and zero arithmetic/OOD auxiliary
    weights.

- `triplet_v3_structure_loss_weight`
  - Weight on native V3 `content/style/sample/fragment` geometry for sampled
    OOD same-style triplets. The metrics expose the four raw terms and their
    sum for both train batches and deterministic OOD validation triplets.
  - The field is valid only for `pred_only` and `bifoa`; default `0.0`.

- `enforce_teacher_gate`
  - If true, abort trainable adaptation unless the selected teacher checkpoint's
    stored seen-style accuracies pass both thresholds below.
  - `--disable_teacher_gate` is reserved for short infrastructure smoke tests.

- `teacher_number_accuracy_min`, `teacher_code_accuracy_min`
  - Minimum diagnostic number accuracy and exact-code accuracy required from the
    frozen source teacher. AGUSA defaults are `0.60` and `0.50`.

- `enforce_baseline_gate`
  - If true, abort trainable adaptation unless zero-shot OOD operation-domain accuracy lies
    between `baseline_accuracy_min` and `baseline_accuracy_max`.

- `baseline_accuracy_min`, `baseline_accuracy_max`
  - Pre-registered lower and upper bounds for a useful adaptation task: below the
    range is too hard, above it has too little headroom.

### AGUSA metrics

- `optim_pred_mse_loss`, `optim_pred_l1_loss`, `optim_pred_direction_loss`
  - Prediction-direction arithmetic losses that update the `a/b` encoder paths.
  - The raw L1 diagnostic can remain nonzero when `plus_l1_loss_weight: 0`; in
    that case it is measured but contributes exactly zero to the objective.

- `optim_target_vq_ce_loss`, `optim_weighted_target_vq_ce_loss`,
  `val_target_vq_ce_loss`
  - Raw train CE, its configured-weight train contribution, and raw OOD
    validation CE for the `target_vq_ce` objective. They are zero for
    `embedding_distance` runs.

- `optim_target_mse_loss`, `optim_target_l1_loss`, `optim_target_direction_loss`
  - Target-direction arithmetic losses that update only the `c` encoder path.

- `effective_target_grad_weight`
  - Scheduled BiFOA target weight at the current step.

- `encoder_grad_norm`, `plus_grad_norm`
  - Gradient norms used to verify whether the encoder and teacher move as intended.

- `source_grad_norm`, `decoder_grad_norm`, `combined_v3_grad_norm`
  - Source-only V3 gradient norm after the source backward pass, decoder gradient
    norm after both streams, and final accumulated V3 gradient norm.

- `optim_weighted_source_v3_loss`, `optim_weighted_arithmetic_loss`
  - The two weighted contributions summed into `optim_loss` for SRJ-BiFOA.

- `optim_ood_self_recon_loss`, `optim_weighted_ood_self_recon_loss`
  - Raw and configured-weight OOD self-reconstruction losses.

- `optim_predicted_image_recon_loss`, `optim_weighted_predicted_image_recon_loss`
  - Raw and configured-weight predicted-image reconstruction losses.

- `val_pred_direction_objective`, `val_ood_self_recon_loss`,
  `val_predicted_image_recon_loss`
  - Component losses underlying the combined label-free `val_objective` used
    for checkpoint selection. Inactive components are recorded as zero.

- `val_addition_number_accuracy`
  - Maps the predicted atom through the current, freshly estimated source
    code-to-letter mapping and compares it with the sampled arithmetic target.

- `val_addition_fixed_number_accuracy`
  - The same predictions decoded through the fixed run-start source mapping.
  - A gap from `val_addition_number_accuracy` directly exposes mapping drift.

- `val_addition_exact_code_accuracy`
  - Fraction of predicted atom indices exactly equal to the current atom index
  assigned to observed `x_c`.

- `val_label_majority_code_accuracy`
  - AGUSA's LMCA curve, evaluated on the configured full ordered addition table
    with the current source label-to-majority-code mapping (231 A-U pairs or
    136 HEX no-carry pairs). It isolates the operator from OOD image
    encoding errors.
- `val_label_majority_code_correct_count`, `val_label_majority_code_count`,
  `val_label_majority_code_mapped_count`,
  `val_label_majority_code_missing_mapping_count`
  - Coverage and numerator fields for the AGUSA LMCA diagnostic.

- `mlccr_operation`, `mlccr_all` and their count fields
  - Generic current balanced source-mapping health for the arithmetic domain and
    complete `content_symbols` vocabulary. Numeric aliases such as `mlccr_21`,
    `mlccr_26`, or `mlccr_16` are also written for reproducibility.
  - They are plotted in the source representation-health panel.

- `val_addition_count`, `val_addition_unique_pair_count`
  - Number of deterministic OOD validation predictions and distinct ordered
    `(a,b)` pairs represented. Sampling uses fixed seed `7701` at every step.

- `optim_source_v3_*`, `source_val_v3_*`
  - Full original V3 loss components on the current source train page batch and
    deterministic held-out source pages.

- `codebook_max_abs_drift`, `plus_max_abs_drift`
  - Maximum absolute drift from initialization. Both must remain zero for legacy
    BiFOA. In SRJ-BiFOA, source-driven codebook drift is expected when
    `source_update_codebook: true`; plus drift must still be zero unless its
    trainability flag is enabled.

- `encoder_*_drift`, `decoder_*_drift`, `codebook_*_from_init`, `plus_*_from_init`
  - Component-level max-absolute, RMS, and relative-L2 displacement. Codebook
    metrics also include mean/max per-atom L2 movement.

- `source_assignment_agreement`
  - Fraction of deterministic source validation fragments whose exact VQ index
    still matches the initial source checkpoint assignment.

- `source_val_au_accuracy`, `source_val_az_accuracy`,
  `source_val_oracle_one_to_one_accuracy`, `source_val_active_codes`,
  `source_val_usage_perplexity`
  - Source-domain semantic and dictionary-health diagnostics. Labels are used
    only after inference and never enter either optimization stream.

- `source_mapping_majority_agreement`, `source_mapping_majority_agreement_au`
  - Fraction of source code-majority labels that still match the independently
    estimated run-start mapping, over A-Z or A-U reference codes respectively.

- `optim_ood_codebook_update_enabled`, `optim_ood_codebook_ema_update_weight`
  - Whether the current step admitted OOD codebook EMA updates and their
    effective weight.

### SRJ-BiFOA stability rule

If a source-anchored run still loses code purity, assignment agreement, active
codes, or usage perplexity, treat the first occurrence as a loss-balance problem,
not an immediate scientific rejection. Reduce arithmetic MSE/L1 or target-side
weights, or strengthen `source_v3_loss_weight`, and repeat the registered
stability run before interpreting adaptation accuracy.

- `val_au_accuracy`, `val_az_accuracy`, `val_active_codes`, `val_usage_perplexity`,
  `val_oracle_one_to_one_accuracy`
  - OOD validation recognition under the current source mapping, plus code usage
    and an oracle one-to-one diagnostic. Labels are used only after inference.

- `val_fixed_au_accuracy`, `val_fixed_az_accuracy`
  - OOD recognition decoded with the run-start source mapping, retained only as
    an explicit code-identity/retention diagnostic.

- `val_local_majority_vs_current_source_agreement`,
  `val_local_majority_vs_fixed_source_agreement`
  - Compare the OOD validation set's freshly recomputed local code-majority labels
    with the current or run-start source mappings. These distinguish target-style
    remapping from source-side mapping drift.

- `page_records` in `baseline.json` and `adaptation_summary.json`
  - Per-page A-U/A-Z correct and total counts keyed by page path.
  - Enables paired hierarchical bootstrap across identical OOD test pages and
  adaptation seeds without storing per-image logits.

### AGUSA resume

- `resume_checkpoint`
  - `src.adapt` checkpoint whose `v3_model`, `addition_model`, step, and optional
    optimizer state are restored before continuing the same run directory.
  - The resumed run must keep the same `run_name`, architecture, trainability
    scope, and optimizer parameter groups.
  - CLI: `--resume_checkpoint runs/<run_name>/latest.pt`.

- `resume_optimizer`
  - Restores AdamW moments and parameter-group state. Defaults to `true` when an
    adaptation resume checkpoint is supplied.
  - CLI `--no_resume_optimizer` intentionally starts fresh optimizer state.

- `resume_start_step`, `resolved_resume_checkpoint`
  - Runtime metadata written to the resolved run config. Loss schedules continue
    from the absolute restored step; metrics append to the existing files.
  - Source assignment and component drift remain measured against the original
    pretrained V3, not against the resumed checkpoint.

## Visualization

- `vis_interval`
  - Train-entry example/heatmap/confusion cadence in optimizer steps; default
    `2000`. Evaluations and scalar curves still run every `eval_interval`.
  - A non-aligned visualization step also triggers evaluation. The final step
    is rendered even if not divisible by the interval; `0` disables periodic
    example figures. Adaptation uses its separate `adaptation_visual_interval`.
  - Training completion reloads `best_1.pt` and writes independent
    `*_best_1_step_<N>.png` figures and `best_1_evaluation.json`.
  - `eval_confusion.png` is the latest periodic snapshot;
    `eval_confusion_step_<N>.png` retains its step-specific copy.

- `vis_num_examples`
  - Number of random eval/test triplets shown in each `triplet_grid_step_<N>.png`.

- `vis_sample_seed`
  - Optional seed for triplet-grid sampling.
  - If omitted, defaults to `seed`.
  - Each decoded prediction is annotated with its actual VQ index and current
    code-to-number mapping (`?` if unavailable). A JSON sidecar records these
    assignments and the displayed equations. This mapping is diagnostic only.

- `triplet_grid_keep_last`
  - Number of `triplet_grid_step_<N>.png` files to keep per run.
  - Defaults to `3`.
  - `0` disables pruning and keeps all triplet grids. The two HEX codeRecon
    configs use `0` to retain every 2000-step comparison.
  - Pruning removes matching JSON sidecars; independent best-checkpoint grids
    are always retained.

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

## Seen-Style New-Content Fine-tuning

Entry point: `python -m src.finetune_content`. This is a separate mode from
`src.finetune_v3` and `src.adapt`: new A-F pages have six fragments, old HEX
pages have sixteen, and the shared codebook expands from16 to configurable K.
No plus-net is used. K22 is the legacy default; fresh K32 configs add16 atoms.

| Field | Formal setting | Meaning |
|---|---|---|
|`adaptation_mode`|`v3_new_content`|Select this entrypoint's validated contract.|
|`run_name`, `output_root`|dated name, `runs`|Artifact directory; refuse an existing metrics file.|
|`device`|`cuda`|Compute device; CLI requires a SLURM allocation.|
|`seed`|0|Training RNG and unlabeled KMeans initialization seed.|
|`v3_root`|VVI repository|Native model and V3 loss implementation.|
|`v3_config`|RANK2 source config|Architecture, native EMA settings, source provenance; loss is replaced by the explicit objective below.|
|`v3_checkpoint`|macro-best epoch59|Original K16 source, not an adapted checkpoint.|
|`content_codebook_size`|22 default;32 in H3|Integer >16. Total K after expansion, NOT the number of new characters. Append K-16 unlabeled new-train KMeans centroids; labels stay22. Cannot change during resume. K>22 disables Hungarian evaluation and prioritizes purity/current-majority recognition.|
|`expanded_checkpoint`|shared `expanded_initial.pt` per K|Prepare once with `--prepare`: old tensors/prefix exact, K-16 new-train KMeans centers appended; strict size loading and provenance hashes checked. Never reuse a K22 expansion for K32.|
|`old_data_root`|`HexDigitsV2`; H5 `HexDigitsV2AllContentOODColors/old`|Old16 CONTENT `train/val/test` pages. Palette comes from this dataset, not the word old; H5 uses only new colors. Only replay arms optimize these train images.|
|`new_data_root`|`HexDigitsV2NewContent`; H5 `HexDigitsV2AllContentOODColors/new`|New A-F `train/val/test`. H1-H4 use old colors; H5 uses new colors. A changed dataset requires a separately prepared expansion with a matching manifest hash.|
|`source_replay_enabled`|false/true|Add old-content training images; no relation to an OOD-style mixture. K32 H4 disables it:384 new images per step instead of H3's384+384, old training losses zero, old calibration/validation/test unchanged. All K atoms still image-EMA update; native threshold is not rescaled.|
|`content_forward_mode`|`separate` (legacy), `mixed` (new continuation)|`separate` forwards new then old pages through shared weights. `mixed` concatenates images for ONE encoder/VQ/decoder forward, then restores new6/old16-fragment page axes for losses; each active BN updates once. No-replay has one forward in either mode. Requires native unprojected EMA VQ, fragment-style decoder and no rank loss.|
|`resume_checkpoint`|unset, or parent `latest.pt`|Restore V3 weights, BN, VQ/EMA and AdamW state into a NEW run directory. Parent `best_1.pt` remains a candidate under the same selector. Enforces source/data/loss/LR/batch/eval-pool compatibility; `content_forward_mode` may intentionally change. RNG and shuffled loaders restart at `seed` because legacy checkpoints lack cursors; not bitwise uninterrupted training. CLI override supported.|
|`replay_loss_weight`|1|Outer multiplier for the complete old-domain objective; unused when replay is off.|
|`finetune_structure_loss_weight`|0/1|Weight of each of the four V3 losses, in BOTH new and replay domains.|
|`new_batch_size`|64|New pages per step:384 images. Full batches only.|
|`old_batch_size`|24|Additional old pages per replay step:384 images. Equal image count is validated. Retained but unused for optimization when replay is disabled.|
|`eval_batch_size`|16|Page minibatch for calibration/evaluation; no tail dropping.|
|`mapping_pages_per_style`|16|Train-only calibration pages per style per domain; gives128 examples for each of22 labels. Also controls the new-train initialization feature pool during `--prepare`.|
|`val_pages_per_style`|16|Balanced held-out validation pages per style/domain.|
|`test_pages_per_style`|256|Balanced held-out test pages per style/domain, initial/best/final only. Old test is a subset, not the historical full160k-image test.|
|`num_workers`|4|Training DataLoader workers per stream, persistent with prefetch2; eval uses0.|
|`learning_rate`|1e-4|AdamW LR for encoder and decoder, including BN affine parameters.|
|`weight_decay`|.01|AdamW parameter decay; VQ has no optimizer parameters.|
|`max_steps`|10000 fresh;40000 continuation|CUMULATIVE optimizer-step target. Resuming10000 with40000 adds30000 steps; must exceed the checkpoint step.|
|`eval_interval`|250|Evaluate fresh0/1, or resume-step/resume+1, then every interval and final. Continuation metrics start at resume-step; original step0 baseline is retained separately.|
|`visual_interval`|1000|Joint22-label x K-code confusion/usage, joint old+new and all-K-atom reconstruction, plus per-domain figures. Baseline, resume point, final and global selected best also rendered.|

Fixed first-protocol choices: fragment-style decoding; BN statistics update;
reconstruction weight1; native image commitment weight.1; relativity15;
no rank/arithmetic loss. All K atoms update via a single image-only EMA call
after backward, with inherited decay.98/dead-code threshold16. Eval never
changes EMA. The V3-loss-off arm still reconstructs and commits to atoms.
The optimizer objective is `L_new + replay_enabled * replay_loss_weight * L_old`.
Checkpoint selection is always **new validation reconstruction MSE**, independent
of the V3 loss/replay switch, and never recognition.

Resolved fields: `resolved_loss_config`, `resolved_v3_checkpoint`,
`expanded_checkpoint_sha256`, `checkpoint_selection`. The shared expansion
metadata records source/dataset hashes, initialization page paths and method.
H5 all-content-OOD configs change only data roots, expansion path and run name
relative to H3; optimization settings are unchanged. All22 labels have256 train,
64 val and256 test images per style, unlike H3's10000 old-content train pages/
style. In H5 `old_*` means old CONTENT in new colors, NOT original-style retention.
Generate with `scripts/generate_hex_allcontent_ood.py` (SLURM only); paired
preflight is `scripts/check_content_k32.py --allcontent-ood`. Both arms share
the new TRAIN-only KMeans expansion, never a previously fine-tuned checkpoint.
The emitted `pipeline.md/json` specifies streams, losses and gradient targets.
`continuation.json` records parent paths/hashes, previous/current forward modes,
start/target/additional steps, inherited best and RNG policy. The original run
is never overwritten. `resume_evaluation.json` captures current-map validation
before new updates; `baseline.json` remains the original expanded initialization.
The global best can predate the intervention; use its recorded step rather than
calling it a mixed-forward checkpoint automatically.

Actual native EMA replacement events are recorded in `ema_replacements.jsonl`
(created only when a reset occurs). `ema_replacements_since_start` and
`ema_old_slot_replacements_since_start` count events over the current training
segment, not inferred vector drift and not inherited historical resets.
K does not create K semantic labels: all physical slots remain available to
both domains. `overcomplete`, `n_codes`, `n_labels` identify the metric policy.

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

- `resolved_canonical_code_mapping_path`, `resolved_canonical_code_mapping_sha256`
  - Absolute AOST mapping path and its content checksum.

- `resolved_addition_init_checkpoint`, `resolved_addition_init_checkpoint_sha256`,
  `resolved_addition_init_source_step`
  - Frozen operator initialization provenance copied into each joint run.

- `resolved_resume_step`
  - Checkpoint step loaded when resuming.
