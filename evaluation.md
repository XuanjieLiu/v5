# V5 evaluation guide

This document defines metrics and visualizations only. Research conclusions and
run status belong in [EXPERIMENT_SUMMARY.md](EXPERIMENT_SUMMARY.md) and the
[research directions](research/directions).

This guide explains how V5 metrics and visualizations are computed, how to read them, and what ideal behavior should look like. All metrics here are diagnostics. The training objective remains label-free unless explicitly stated otherwise in a config.

## Dataset Splits

V5 uses ordered addition triples:

```text
(a, b, c), where a + b = c and 0 <= a,b,c <= 20
```

There are 231 valid ordered pairs/triples:

```text
21 + 20 + ... + 1 = 231
```

The uppercase mapping is:

```text
0=A, 1=B, ..., 20=U
```

This mapping is used to construct perceptual triplets from glyph images. It is not a training target. A training item contains three images:

```text
(x_a, x_b, x_c)
```

The model sees frozen V3 representations of these images.

Two split modes matter:

- `triplet_split_mode: all`: train and eval both contain all 231 numeric pairs, but train images come from `letter_train_dir` and eval images come from `letter_eval_dir`.
- `triplet_split_mode: random`: ordered pairs are split by `train_ratio`. With `train_ratio: 0.3`, train has 69 pairs and eval has 162 pairs.

## Loss Metrics

### `loss`

What it measures:

- The weighted training/eval objective assembled from the active config.
- It may include MSE, VQ CE, projector reconstruction, symmetry, and commit losses.

How to read it:

- Lower is better within the same config.
- Do not compare absolute `loss` values across configs with different loss weights or prediction modes.

Ideal:

- Decreases steadily and correlates with rising `code_accuracy` and `number_accuracy`.

### `plus_loss`

What it measures:

- `MSE(pred_vq, target_content_vq)`.
- `pred_vq` is the predicted content after quantization/STE or code-logit soft/hard projection.
- `target_content_vq` is the frozen V3 quantized content of the observed target image `x_c`.

How to read it:

- Useful for MSE+STE configs.
- In `prediction_mode: code_logits`, it is a diagnostic and may not be the optimized loss.

Ideal:

- Low and decreasing, with accuracy also improving.

### `raw_plus_loss`

What it measures:

- Optional MSE before VQ quantization, when the raw prediction shape matches content space.

How to read it:

- Only meaningful when `raw_plus_loss_weight > 0`.

Ideal:

- Should decrease if enabled, but it is secondary to target VQ/code behavior.

### `target_vq_ce_loss`

What it measures:

- Cross-entropy against the V3 VQ index of the observed target image `x_c`.
- In `hard` mode, the target is the exact VQ atom id of `x_c`.
- In `soft` mode, the target distribution is derived from distances between `x_c` content and all VQ codebook atoms.

Why it is label-free:

- The target comes from the perceptual target image `x_c`, not from the symbolic number or letter label.

How to read it:

- Lower is better.
- This is currently the strongest legal signal in short runs.

Ideal:

- CE falls while `code_accuracy` and `number_accuracy` rise.

### `projector_recon_loss`

What it measures:

- Reconstruction MSE for `operation_space: learned`.
- The learned projector encodes 512-d V3 content to a low-dimensional operation space and decodes it back.

How to read it:

- Confirms the learned bottleneck has not collapsed.
- A low reconstruction loss alone does not mean addition is learned.

Ideal:

- Drops quickly and stays low, while `plus_loss` and accuracies also improve.

### `symmetry_loss`

What it measures:

- Optional ELPIS-style content consistency over compositions such as `(a+b)+c` and `(a+c)+b`.

How to read it:

- Only meaningful when `use_symmetry: true`.
- It regularizes algebraic structure but is not itself a labelled accuracy.

Ideal:

- Decreases without hurting direct addition accuracy.

### `commit_loss`

What it measures:

- VQ commit loss from the predicted content quantization path.

How to read it:

- Mostly a stability diagnostic for content prediction modes.

Ideal:

- Stable and not dominating the total objective.

## Accuracy Metrics

### `code_accuracy`

What it measures:

- Exact VQ atom match:

```text
predicted VQ atom id == V3 VQ atom id of target image x_c
```

How to read it:

- This is the stricter diagnostic.
- It can be low even if the predicted atom corresponds to the right symbolic number, because V3 may use multiple atoms for one number/style family.

Ideal:

- Approaches the V3 oracle exact-code ceiling.
- Earlier diagnostics found the exact-code oracle is below perfect because V3 has aliasing/style variation.

### `number_accuracy`

What it measures:

- Re-estimates `code -> majority label` from the **current V3 state**, maps the
  predicted atom through that current probe, then compares it with `c`.
- Whenever the encoder or codebook is mutable, the mapping is recomputed before
  every evaluation; a config cannot disable this refresh.

Important:

- This is a labelled diagnostic probe only.
- It is not used in the training loss.

How to read it:

- Less strict than `code_accuracy`.
- It can be higher than `code_accuracy` when several VQ atoms map to the same number.
- It can also be misleading if the V3 code-to-number mapping is ambiguous.

### `fixed_number_accuracy`

- Decodes the same predictions with the run-start majority mapping.
- This is an explicit atom-identity retention diagnostic, not the default
  semantic accuracy. A gap from `number_accuracy` means the majority mapping
  moved during training.

### `v3_mapping_majority_agreement`

```text
#{source codes whose current majority label equals the initial majority label}
---------------------------------------------------------------------------
                  #{source codes compared}
```

- `v3_mapping_majority_agreement_au` applies the same computation to initial
  A-U codes only.
- These mappings are independently estimated from source pages at each eval;
  they are not inferred from assignment agreement or codebook distance.

Ideal:

- Approaches the V3 oracle number ceiling.
- Earlier diagnostics found the number oracle can be much higher than exact-code oracle.

## `metrics.csv` and `metrics.jsonl`

What they contain:

- One row/object per eval event.
- Each row has train and eval versions of the loss and accuracy metrics.

How to read them:

- Use `eval_*` metrics for held-out style/image generalization.
- Use `train_*` metrics to diagnose optimization on the training split.
- A good run should improve both, with eval not lagging too far behind train.

Ideal:

- `eval_target_vq_ce_loss` or `eval_plus_loss` decreases.
- `eval_code_accuracy` and `eval_number_accuracy` rise.
- Train/eval gaps stay small unless intentionally overfitting.

## `metrics.png`

What it shows:

- Left panel: train/eval loss curves from `metrics.csv`.
- Middle panel: diagnostic train/eval number and exact-code accuracy.
- Right panel: weighted V3 and addition contributions when joint training records them.

How to read it:

- Compare curves within a single run.
- Do not compare absolute loss levels across configs unless their loss definitions match.
- `number_accuracy` and `code_accuracy` answer different questions:
  - `code_accuracy`: exact VQ target atom match.
  - `number_accuracy`: symbolic number after a diagnostic VQ-to-number mapping.

Ideal:

- Loss decreases smoothly.
- Both eval accuracies trend upward.
- `number_accuracy` may be above `code_accuracy`, but both should improve.

## `v3_diagnostics.png`

What it shows:

- V3 content-code diagnostics over training steps.
- The figure is generated from `metrics.csv`.
- Heavy V3 diagnostics are not run at every eval row. They run at step 1, at `v3_diag_interval`, at resume step + 1, and at the final step. Non-diagnostic rows have empty/NaN diagnostic fields and are skipped by the plot.
- Labels, numbers, letters, and style ids are used only as probes here. They are not training targets.

How the diagnostic dataset is built:

- The evaluator loads up to `v3_diag_max_pages` pages from `letter_train_dir`.
- Each page is split into all uppercase fragments.
- Each fragment is encoded by the current V3 encoder and quantized with `freeze_codebook=True`.
- For every fragment, the evaluator records:

```text
letter/number label y
style label s
VQ atom/code k
```

These records define three count tables:

```text
label_to_code_counts[y, k] = number of fragments with label y assigned to code k
code_to_label_counts[k, y] = number of fragments assigned to code k with label y
code_to_style_counts[k, s] = number of fragments assigned to code k with style s
```

### One-to-one mapping panel

#### `v3_diag_one_to_one_score`

What it measures:

- A compact score for how close the content VQ mapping is to a one-label-per-code relationship.
- Higher is better.

Formula:

```text
one_to_one_score =
  mean(
    label_majority_micro_purity,
    code_majority_micro_purity,
    unique_majority_code_fraction,
    one_to_one_label_fraction
  )
```

How to read it:

- Near `1.0`: labels concentrate into stable codes, codes mostly mean one label, and labels are not sharing the same majority code.
- Low value: the content VQ mapping is aliased, collapsed, or many labels share codes.

Important:

- This is a diagnostic composite, not a loss.
- It can stay high while addition accuracy is still low; that means V3 symbols are identifiable but plus-net has not learned addition yet.

#### `v3_diag_one_to_one_label_fraction`

What it measures:

- For each label, find its majority VQ code.
- Count how many labels have a majority code that no other label also uses as its majority code.
- Higher is better.

Formula:

```text
majority_code(y) = argmax_k label_to_code_counts[y, k]
one_to_one_label_fraction =
  #{ y : majority_code(y) is used by exactly one label } / num_labels
```

How to read it:

- `1.0`: every label's majority code is unique to that label.
- Low value: many labels share the same majority code, suggesting symbolic collision.

#### `v3_diag_unique_majority_code_fraction`

What it measures:

- How many distinct majority codes are used across labels.
- Higher is better.

Formula:

```text
unique_majority_code_fraction =
  #{ unique majority_code(y) over all labels y } / num_labels
```

How to read it:

- `1.0`: the labels collectively use as many majority codes as there are labels.
- Lower values mean multiple labels share majority codes.

Difference from `one_to_one_label_fraction`:

- `unique_majority_code_fraction` only counts coverage of distinct majority codes.
- `one_to_one_label_fraction` counts labels whose majority code is not shared.
- Example: if two labels share one code and all other labels are unique, unique-code coverage drops a little, and exactly those two labels fail the one-to-one-label test.

### Letter/code purity panel

#### `v3_diag_label_majority_micro_purity`

What it measures:

- For each label, how concentrated its fragments are in that label's majority code.
- Higher is better.

Formula:

```text
label_majority_micro_purity =
  sum_y max_k label_to_code_counts[y, k]
  / sum_y sum_k label_to_code_counts[y, k]
```

How to read it:

- High value: each label consistently maps to a dominant code.
- Low value: one label is scattered across many codes.

Failure mode it catches:

- A label such as `G` being split across many codes depending on style, stroke, or page.

#### `v3_diag_code_majority_micro_purity`

What it measures:

- For each observed VQ code, how consistently that code corresponds to one label.
- Higher is better.

Formula:

```text
code_majority_micro_purity =
  sum_k max_y code_to_label_counts[k, y]
  / sum_k sum_y code_to_label_counts[k, y]
```

How to read it:

- High value: each used code has a clear letter/number meaning.
- Low value: the same code is reused by multiple labels.

Failure mode it catches:

- Symbol collision, where one code is used for several letters.

Relationship to `label_majority_micro_purity`:

- Label purity asks: "Does each label mostly choose one code?"
- Code purity asks: "Does each code mostly mean one label?"
- A useful symbolic code needs both.

#### `v3_diag_label_coverage`

What it measures:

- Fraction of labels in `[number_min, number_max]` observed in the diagnostic sample.
- Higher is better, but in normal uppercase runs it should be `1.0`.

Formula:

```text
label_coverage =
  #{ labels with at least one observed fragment } / num_labels
```

How to read it:

- If this is below `1.0`, the diagnostic sample is missing some labels, so one-to-one metrics are less reliable.
- With normal uppercase pages and `number_max=20`, it should cover all labels `A` through `U`.

### Style leakage and codebook drift panel

#### `v3_diag_content_style_leakage_over_chance`

What it measures:

- How much style information is present in content VQ codes.
- Lower is better for disentanglement.

Computation:

1. For each VQ code, count which styles appear in fragments assigned to that code.
2. Compute code-to-style majority purity:

```text
content_style_majority_micro_purity =
  sum_k max_s code_to_style_counts[k, s]
  / sum_k sum_s code_to_style_counts[k, s]
```

3. Normalize above chance:

```text
chance = 1 / observed_style_count
content_style_leakage_over_chance =
  clamp((content_style_majority_micro_purity - chance) / (1 - chance), 0, 1)
```

How to read it:

- `0.0`: style predictability from content code is at chance.
- `1.0`: each content code is perfectly style-specific.
- For V3 disentanglement, lower is better.

Important:

- This metric does not say whether style is reconstructed well.
- It only asks whether content codes leak style identity.

#### `v3_diag_codebook_l2_from_init`

What it measures:

- Mean L2 distance between the current V3 VQ codebook and the codebook loaded from the pretrained V3 checkpoint at the start of the run.
- Lower means the codebook stayed close to the pretrained anchor.

Formula:

```text
v3_diag_codebook_l2_from_init =
  mean_k || current_codebook[k] - initial_codebook[k] ||_2
```

How to read it:

- Near `0`: codebook is frozen or barely moved.
- Large values: VQ codebook geometry has drifted.
- In joint V3 runs, large drift can make addition metrics hard to interpret because the symbolic coordinate system itself is moving.

#### `optim_codebook_l2_from_init`

What it measures:

- Same mean L2 codebook drift idea as `v3_diag_codebook_l2_from_init`, but computed cheaply after optimizer steps and written on every eval row.

Difference from `v3_diag_codebook_l2_from_init`:

- `optim_codebook_l2_from_init` appears at every eval interval.
- `v3_diag_codebook_l2_from_init` appears only when full V3 diagnostics run.

How to read it:

- Use it as an early warning for codebook runaway.
- For frozen-codebook SSJ experiments, it should remain exactly or essentially `0`.

### Prediction codebook update panel

#### `optim_pred_codebook_update_enabled`

What it measures:

- Whether the prediction branch was allowed to update the V3 codebook on that optimizer step.

Values:

```text
1.0 = prediction-branch VQ update was enabled
0.0 = prediction-branch VQ update was frozen
```

How it is determined:

- If `pred_freeze_codebook: true`, this is always `0.0`.
- If `pred_freeze_codebook: false`, the trainer may still gate updates using:
  - `pred_codebook_update_start_step`
  - `pred_codebook_update_interval`
  - `pred_codebook_max_l2_from_init`

How to read it:

- It helps distinguish codebook drift caused by V3's image path from drift caused by plus-net prediction quantization.
- If this is `0.0` but codebook drift rises, the drift came from V3's own image-encoding VQ path.

#### `optim_pred_codebook_ema_update_weight`

What it measures:

- The effective EMA update weight passed to prediction-branch VQ on that optimizer step.

Values:

```text
0.0 = no prediction-branch codebook update happened
positive value = prediction branch updated the codebook with this EMA update multiplier
```

How to read it:

- Useful when testing staged or low-dose prediction-codebook updates.
- It is not a loss weight. It scales the VQ EMA codebook update strength.

### Directional addition gradient panel

#### `optim_pred_direction_loss`

- Weighted MSE+L1 from `pred_vq` to `target_vq.detach()`.
- It updates the plus/prediction path and, with trainable image-backed V3 codes,
  the `a/b` encoder paths.

#### `optim_target_grad_mse_loss`, `optim_target_grad_l1_loss`

- Unscheduled target-side distances from `pred_vq.detach()` to `target_vq`.
- They expose the raw scale of the potential `c`-encoder signal.

#### `optim_target_direction_loss`, `optim_target_grad_weight`

- The scheduled target-side contribution and its effective weight `w(t)`.
- Weight zero reproduces the historical detached-target objective.
- A nonzero value is engineering evidence of an enabled path, not proof that the
  path improves symbolic recognition.

### AGUSA source assignment stability

#### `source_assignment_agreement`

What it measures:

- The fraction of a fixed source-validation fragment set whose current VQ atom
  index is exactly the same as under the initial pretrained V3.
- It measures atom identity stability, not merely whether letters remain
  separable.

Formula:

```text
source_assignment_agreement =
  (1 / N) * sum_i 1[q_t(x_i) == q_0(x_i)]
```

Here `q_0` is the initial encoder-plus-codebook assignment and `q_t` is the
assignment at the current adaptation step. The fragments and their order are
fixed across evaluations.

How to read it:

- `1.0`: every measured fragment retains its original atom id.
- A falling value means the pretrained atom identities are being reassigned.
- It is intentionally strict: a coherent permutation of otherwise good symbols
  counts as disagreement.

#### `source_val_oracle_one_to_one_accuracy`

What it measures:

- Build the current code-by-letter contingency table on source validation
  fragments, then use the Hungarian algorithm to find the best one-to-one
  code-to-letter assignment.
- Report the fraction of fragments classified correctly under that newly fitted
  assignment.

Formula:

```text
M[k, y] = #{i : q_t(x_i) == k and label(x_i) == y}
pi_t = argmax_one_to_one_pi sum_k M[k, pi(k)]
source_val_oracle_one_to_one_accuracy = sum_k M[k, pi_t(k)] / N
```

The labels are used only for this diagnostic probe and never enter adaptation
losses or checkpoint selection.

Why agreement can fall while oracle one-to-one stays high:

- Suppose the initial mapping contains `A -> code 7`, but adaptation moves all A
  fragments coherently to `code 12` while other letters also receive distinct
  new codes. Assignment agreement marks those A fragments wrong because
  `12 != 7`; the Hungarian probe simply learns the new permutation and can still
  classify A correctly.
- V3 reconstruction and VQ objectives are approximately symmetric to atom
  permutation. Joint encoder/codebook motion can therefore preserve a separable
  symbolic partition while changing atom identities.
- A high oracle score with low agreement indicates mostly identity remapping. If
  both decline, the representation is also losing semantic separability.

In the 100k SRJ continuations, source oracle one-to-one remained about
`.813/.822`, while assignment agreement fell to `.684/.630`. This is primarily
code identity remapping, with additional semantic degradation visible in the
lower source and seen-style recognition accuracy.

Post-hoc majority-mapping audit makes the remapping explicit. The weight-30 and
weight-100 selected checkpoints both swap the source identities of S and P,
leaving only `24/26` source/seen code-majority identities unchanged. At 100k,
the corresponding counts are `21/26` and `20/26`; OOD counts are `20/26` and
`18/26`. Therefore fixed-mapping recognition is an identity-retention metric,
not current-semantic recognition, whenever mapping agreement is below `26/26`.

Future reports must include direct `code -> majority label` agreement against
the fixed source mapping. A current-mapping or Hungarian recognition score must
be shown beside fixed-mapping recognition so semantic improvement can be
separated from atom permutation.

### Practical reading checklist

- First check `optim_codebook_l2_from_init`.
  - If it jumps early, the coordinate system is moving and other symbolic metrics are harder to interpret.
- Then check `v3_diag_one_to_one_score`.
  - If it stays high while addition accuracy rises, the run is learning addition without losing symbolic structure.
- Compare label purity and code purity.
  - High label purity but low code purity means labels are consistent but collide into shared codes.
  - Low label purity but high code purity means codes are specific, but labels scatter across multiple codes.
- Check style leakage.
  - If it rises, content codes are becoming style-specific, which violates the intended V3 disentanglement.
- For frozen-codebook SSJ runs, the clean target pattern is:

```text
optim_codebook_l2_from_init ~= 0
v3_diag_one_to_one_score stable or rising
v3_diag_content_style_leakage_over_chance low
eval_code_accuracy and eval_number_accuracy rising
```

## `train_addition_heatmap.png`

What it shows:

- Per-pair diagnostic number accuracy for pairs in the train split.
- X-axis is `b`; Y-axis is `a`.

Blank cells:

- Pair is absent from the train split, or invalid because `a+b>20`.

Why cells are often 0 or 1:

- Current deterministic eval samples one perceptual example per present pair.
- With one example per pair, per-cell accuracy is binary.
- Intermediate values require repeated eval samples per pair.

Ideal:

- Present valid train cells become bright/yellow.
- Blank cells remain blank.

## `eval_addition_heatmap.png`

What it shows:

- Per-pair diagnostic number accuracy for pairs in the eval/test split.
- X-axis is `b`; Y-axis is `a`.

Blank cells:

- Pair is absent from the eval split, or invalid because `a+b>20`.

How to read it:

- This is the best visual summary of which held-out pairs/styles are working.
- In `triplet_split_mode: all`, all 231 valid pairs are present, but evaluated on held-out image pages/styles.
- In `triplet_split_mode: random`, only eval-split pairs are shown.

Ideal:

- Present valid eval cells become bright/yellow.
- Generalization failures appear as dark present cells, not blank cells.

## `eval_confusion.png`

What it shows:

- Rows are target numbers.
- Columns are predicted numbers after the diagnostic VQ-to-number mapping.

How to read it:

- Diagonal mass means correct symbolic addition.
- Vertical or horizontal bands indicate systematic prediction collapse.
- Off-diagonal patterns show biased errors, such as consistently underpredicting or overpredicting.

Ideal:

- Bright diagonal, little off-diagonal mass.

## `triplet_grid_step_<N>.png`

What it shows:

- Random eval/test triplets at a given step.
- Columns are:

```text
a image | b image | target c image | predicted c image
```

Sampling:

- The grid samples from the eval/test loader.
- It uses `vis_sample_seed + step * 1009` for reproducible random samples.
- It does not use the first sorted batch, so it should not always start with `A+A=A`.

How to read it:

- Use it for qualitative inspection of decoded predictions.
- It is especially useful for spotting collapse, blurry prototypes, style leakage, or repeated predictions.

Ideal:

- The predicted `c` image should have the target content identity.
- Style may follow the target-style decode path used for visualization.

## AGUSA Adaptation Metrics

`src.adapt` writes a separate adaptation schema:

- `val_objective`: label-free validation objective used for checkpoint selection.
- `val_au_accuracy`, `val_az_accuracy`: diagnostic recognition through the
  current source code-to-letter mapping, freshly re-estimated at each eval.
- `val_fixed_au_accuracy`, `val_fixed_az_accuracy`: the corresponding explicit
  run-start mapping controls. None of these diagnostics enter the loss.
- `val_active_codes`, `val_usage_perplexity`: code-usage health on OOD pages.
- `val_oracle_one_to_one_accuracy`: labelled oracle diagnostic, not a selection target.
- `val_addition_number_accuracy`: the predicted atom is translated with the
  current source mapping and compared with arithmetic target `c`.
- `val_addition_fixed_number_accuracy`: the same prediction translated with the
  run-start mapping; this asks whether original atom identities were retained.
- `val_addition_exact_code_accuracy`: predicted atom id equals the current VQ
  atom id of observed target image `x_c`. This is stricter about current atom
  identity and can disagree with number accuracy when codes are remapped.
- `val_addition_count`, `val_addition_unique_pair_count`: evaluated predictions
  and covered ordered `(a,b)` pairs. Every validation uses seed `7701`, eight
  pairs per page, and the same deterministic OOD pages, so step-wise curves are
  directly comparable.
- `effective_target_grad_weight`: scheduled BiFOA `c`-gradient weight.
- `encoder_grad_norm`, `plus_grad_norm`: confirm the intended trainable/frozen paths.
- `plus_max_abs_drift` must remain exactly zero for these frozen-teacher arms.
  `codebook_max_abs_drift` may be nonzero because source replay updates the VQ
  dictionary; `optim_ood_codebook_update_enabled` must remain zero, separating
  source-driven dictionary motion from forbidden OOD updates.

`baseline.json` evaluates OOD and seen-style pages before optimization.
`adaptation_summary.json` stores baseline/final metrics, per-style results,
per-page paired-bootstrap records, retention deltas, and frozen-component drift.
OOD test is read only at step 0 and final; periodic rows use OOD validation.

`vis/adaptation_curves.png` uses a 2-by-3 layout:

1. Combined label-free validation objective and active component objectives.
2. OOD A-U/A-Z recognition under current and fixed source mappings.
3. OOD addition number accuracy under current/fixed mappings and exact-code accuracy.
4. Target-gradient weight and active OOD reconstruction losses.
5. OOD oracle one-to-one accuracy from a newly fitted Hungarian mapping.
6. Source assignment agreement and source oracle one-to-one accuracy.

Panel 2 separates current semantics from original atom identity. Panel 5 shows
both Hungarian separability and the OOD set's current local-majority agreement
with the fixed source semantics. Panel 3 measures the operator under both mapping
interpretations. A healthy adaptation should improve current-mapping arithmetic
without silently trading away fixed identity, separability, or source health.
Missing fields in historical metrics are omitted, so old runs remain plottable.

## Checkpoint Files

### `latest.pt`

What it is:

- The latest checkpoint at the most recent eval point.

### `best_1.pt`

What they are:

- The retained best checkpoint sorted by the run's label-free eval objective.
- Current artifact policy keeps only `latest.pt` and `best_1.pt`.

Important:

- Best eval loss is not always best `number_accuracy`.
- For scientific comparison, inspect `metrics.csv` and report both loss and diagnostic accuracies.

## Current Interpretation Rules

- Treat `number_accuracy` and all number heatmaps as labelled probes, not training evidence by themselves.
- A result is most convincing when:
  - the training loss is label-free,
  - eval `code_accuracy` rises,
  - eval `number_accuracy` rises,
  - heatmaps brighten on present pairs,
  - triplet grids stop showing collapse or repeated prototypes.
- If `loss` improves but both accuracies stay near chance, the model is optimizing a weak surrogate without learning useful addition.
