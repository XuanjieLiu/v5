# V5 evaluation guide

This document defines metrics and visualizations only. Research conclusions and
run status belong in [EXPERIMENT_SUMMARY.md](EXPERIMENT_SUMMARY.md) and the
[research directions](research/directions).

This guide explains how V5 metrics and visualizations are computed, how to read them, and what ideal behavior should look like. All metrics here are diagnostics. The training objective remains label-free unless explicitly stated otherwise in a config.

## Metric Types And Comparison Rules

Before comparing two curves, identify their statistical unit. V5 uses five
different units that all produce numbers in `[0,1]` but do not mean the same
thing:

| Unit | Typical denominator | Example | What one observation means |
|---|---:|---|---|
| image fragment | number of images | recognition, Hungarian accuracy | one encoded glyph |
| image triplet | number of sampled additions | number/exact-code accuracy | one perceptual `a+b=c` trial |
| symbolic pair | 231 A-U pairs | LMCA, CATA | one idealized arithmetic construction |
| VQ code atom | number of compared active codes | majority-mapping agreement | one code identity |
| content label | 21 or 26 labels | MLCCR | one letter/number identity |

Metrics with different units may be shown together only to diagnose different
failure modes. Their magnitudes must not be subtracted or ranked as if they were
the same accuracy. In particular:

- Hungarian accuracy is fragment-weighted and permutation-invariant.
- majority-mapping agreement is code-weighted and code-id-sensitive.
- assignment agreement is fragment-weighted but requires the exact original
  code id.
- MLCCR is label-weighted and ignores within-label concentration.

The sections below state the dataset, denominator, mapping source, and
permutation sensitivity for every AGUSA curve.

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

### `eval_label_majority_code_accuracy` (`LMCA`)

Full name: **Label-Majority-Code Arithmetic Accuracy**.

LMCA asks how accurately the addition operator would work under an idealized
encoder that always emits the current majority VQ code of the image label. At
each evaluation, first estimate the current source contingency counts
`N(label, code)` and define:

```text
m(label) = argmax_code N(label, code)
```

Then replace image encodings with codebook atoms and evaluate every configured
arithmetic triplet directly:

```text
predicted_code = Plus(codebook[m(a)], codebook[m(b)])
correct        = predicted_code == m(c)
```

Formally:

```text
LMCA = (1 / |T|) * sum_(a,b,c in T)
       1[all three mappings exist and predicted_code == m(c)]
```

- A triplet with a missing `a`, `b`, or `c` majority-code mapping is retained
  in the denominator and counted as incorrect.
- `eval_label_majority_code_count`, `eval_label_majority_code_mapped_count`, and
  `eval_label_majority_code_missing_mapping_count` expose that coverage
  explicitly.
- The standard training entry writes matched `train_*` and `eval_*` LMCA fields
  on their respective arithmetic-pair splits. AGUSA writes
  `val_label_majority_code_accuracy` and corresponding count fields.
- Whenever the V3 encoder or codebook is trainable, the mapping is freshly
  estimated from the current V3 state before LMCA is computed.
- LMCA is a labelled diagnostic only. It never contributes to a loss or
  checkpoint selection.

Interpretation:

- High LMCA but low image-based `number_accuracy`: the operator works on the
  current symbolic prototypes; image-level encoder variation or style
  sensitivity is the likely bottleneck.
- Low LMCA: even ideal majority-code inputs do not make the operator implement
  the current arithmetic table; the operator or current code geometry is the
  bottleneck.
- LMCA does not prove a healthy representation. Multiple labels may share one
  majority code, so always read it with active-code, purity, and one-to-one
  diagnostics.
- Unlike `code_accuracy`, LMCA does not use the observed `x_c` encoding. Unlike
  `number_accuracy`, it also idealizes the `a/b` encoder outputs instead of
  evaluating the actual input images.

### `mlccr_21` and `mlccr_26`

Full name: **Majority Label-Code Consistency Rate (MLCCR)**.

MLCCR checks whether each label survives a round trip through the two current
majority mappings. From a balanced code-by-label contingency table define:

```text
major_code(label)  = argmax_code  N(label, code)
major_label(code)  = argmax_label N(label, code)
```

A label is healthy only when both mappings exist and:

```text
major_label(major_code(label)) == label
```

The two reported rates are:

```text
mlccr_21 = healthy labels among A-U / 21
mlccr_26 = healthy labels among A-Z / 26
```

- A missing label-to-majority-code mapping is unhealthy and remains in the
  fixed denominator.
- A label whose majority code is dominated by another label is also unhealthy.
- `*_healthy_label_count`, `*_missing_majority_code_count`, and
  `*_roundtrip_mismatch_count` expose these cases separately.
- The mapping probe loads complete uppercase pages, so every selected page
  contributes exactly one fragment to each A-Z label. The evaluator explicitly
  checks that all 26 label sample counts are equal and raises an error if they
  are not. Mapping JSON files record `label_sample_counts` and
  `label_samples_balanced: true`.
- Whenever the V3 encoder or codebook is mutable, both majority mappings are
  freshly estimated from the current V3 state before every eval.
- MLCCR is a labelled health diagnostic only; it is never optimized or used for
  checkpoint selection.

Interpretation:

- High Hungarian one-to-one with lower MLCCR means a global reassignment can
  still separate labels, but the local majority mappings contain collisions or
  inconsistent code identities.
- `mlccr_21 > mlccr_26` localizes most unhealthy labels to V-Z, outside the
  arithmetic A-U table.
- MLCCR does not measure within-label concentration or code purity magnitude;
  read it together with purity, active-code, and Hungarian diagnostics.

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

- The 2-by-3 overview separates overall loss, addition loss components,
  image-triplet number accuracy, image-triplet exact-code accuracy, idealized
  LMCA/CATA, and weighted V3/addition optimizer contributions.
- In the idealized-operator panel, `train LMCA` and `eval LMCA` are the
  label-majority-code accuracies. For an all-pairs run they use the same current
  majority mapping and the same 231 symbolic constructions, so they are
  expected to coincide.
- Within each panel, when a later curve is numerically or visually
  indistinguishable from one
  already plotted, the later curve uses `--`, `:`, or `-.` rather than another
  solid line. This applies in particular to current/run-start accuracy when the
  mapping has not changed, and to LMCA/CATA curves near `1.0` in AOST.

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

Why historical cells are often 0 or 1:

- Historical configs use `eval_image_triplets_per_pair: 1`, so each present
  pair has one deterministic perceptual trial and its cell is binary.
- AOST correction runs use `eval_image_triplets_per_pair: 16`. For each pair,
  each operand cycles over the eight seen styles twice and changes page in the
  second cycle. A cell is then the mean of 16 distinct image triplets and can
  take values in increments of `1/16`.
- The plot title reports `n/pair`; metrics also store
  `pair_sample_count_min/max`, so the aggregation denominator is auditable.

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
- `val_label_majority_code_accuracy`: LMCA on all 231 A-U pairs using the
  freshly estimated current source label-to-majority-code mapping. It removes
  OOD image-encoding errors from the addition probe and isolates operator
  compatibility with the current symbolic prototypes.
- `mlccr_21`, `mlccr_26`: current source mapping round-trip health for A-U and
  A-Z. These use the same balanced source-page probe refreshed at each eval.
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

### AGUSA metric index

| Plot/field | Dataset | Unit and denominator | Mapping | Main question |
|---|---|---|---|---|
| `val_au_accuracy` | OOD val A-U | fragments | current source majority map | Do current source semantics recognize target-style A-U images? |
| `val_az_accuracy` | OOD val A-Z | fragments | current source majority map | Does recognition generalize outside the arithmetic A-U subset? |
| `val_fixed_au_accuracy` | OOD val A-U | fragments | run-start source majority map | Are original source atom identities still usable on OOD? |
| `source_val_au/az_accuracy` | held-out seen-source val | fragments | current source majority map | What is the matched seen-style recognition reference? |
| `val_oracle_one_to_one_accuracy` | OOD val A-Z | fragments | Hungarian mapping refit on OOD | Are OOD labels separable if code identities may be reassigned? |
| `val_local_majority_vs_current_source_agreement` | OOD val vs source mapping pages | source codes | local OOD majority map vs current source map | Does each code id have the same majority meaning across domains now? |
| `val_local_majority_vs_fixed_source_agreement` | OOD val vs run-start source | run-start source codes | local OOD majority map vs fixed source map | Does each code id retain its original cross-domain meaning? |
| `source_assignment_agreement` | fixed source-val fragments | fragments | exact current id vs initial id | Did each source image keep exactly the same code? |
| `source_mapping_majority_agreement` | current vs initial source mapping | source codes | source majority maps | Did each source code retain its majority label? |
| `source_val_oracle_one_to_one_accuracy` | source val A-Z | fragments | Hungarian mapping refit on source | Is the current source representation semantically separable? |
| `mlccr_21/26` | balanced source mapping set | labels | current bidirectional majority maps | How many labels survive label-code-label round trip? |
| `val_addition_number_accuracy` | deterministic OOD val triplets | triplets | current source majority map | Does the image-conditioned operator predict the target label? |
| `val_addition_exact_code_accuracy` | deterministic OOD val triplets | triplets | none | Does prediction equal the observed target image's current code id? |
| `val_label_majority_code_accuracy` | all 231 A-U pairs | symbolic pairs | current source label-majority codes | Would the operator work with an ideal prototype encoder? |

`source_val_*` is a seen-style reference, not a mathematical upper bound on OOD
performance. It is nevertheless the most direct way to visualize the remaining
domain gap because it uses the same current source mapping and a held-out page
split.

### OOD majority agreement versus Hungarian accuracy

These metrics answer complementary questions but are not directly comparable.
Let `C_ood[k,y]` count OOD fragments with current code `k` and label `y`.

OOD Hungarian accuracy fits the best one-to-one code-to-label permutation:

```text
pi* = argmax_bijection_pi sum_k C_ood[k, pi(k)]
OOD Hungarian accuracy = sum_k C_ood[k, pi*(k)] / number_of_OOD_fragments
```

It is fragment-weighted and ignores atom identity. A coherent permutation such
as all OOD `A` images moving from code 7 to code 12 can still score highly.

OOD majority versus current source first defines independent local majority
labels:

```text
m_ood(k) = argmax_y C_ood[k,y]
m_src(k) = current majority label of code k on balanced source mapping pages
```

Then it computes:

```text
agreement =
  #{k in current source codes : m_ood(k) exists and m_ood(k) == m_src(k)}
  / #{current source codes compared}
```

It is code-weighted and code-id-sensitive. A source code absent on OOD counts as
a mismatch. The run-start variant replaces `m_src` with the initial source
mapping.

Read the pair qualitatively:

| OOD Hungarian | OOD/source majority agreement | Interpretation |
|---|---|---|
| high | high | OOD labels are separable and use source-aligned atom meanings |
| high | low | OOD labels remain separable but atoms are permuted or domain-specific |
| low | high | majority atom meanings agree, but many fragments scatter or collide |
| low | low | both OOD separability and cross-domain semantic alignment are poor |

Do not compute their difference. The old combined subplot encouraged precisely
that misreading, so the current visualization places them in separate panels.

### Mapping refresh contract

When the V3 encoder or codebook is trainable, every periodic AGUSA evaluation
uses the following order:

1. Put V3 and the addition model in evaluation mode.
2. Re-encode the balanced source mapping pages with the current V3.
3. Rebuild both current `code -> majority label` and
   `label -> majority code` mappings.
4. Save `source_code_to_letter_mapping_step_<step>.json`.
5. Evaluate the OOD objective, recognition, arithmetic, MLCCR, and source
   health metrics.

The mapping probe is label-balanced because every evaluated V3 page contains
exactly one fragment for each of A-Z. The `mapping_max_pages` limit therefore
changes the number of examples per label, but not their relative frequency.

The mappings called `fixed` or `run-start` are the only intentional exception:
they are copied before adaptation and never refreshed. They measure retention
of the original atom semantics. Metrics called `current` use the freshly
rebuilt source mapping. Metrics called `local` or `oracle` rebuild a mapping or
assignment from the dataset being evaluated at that same step.

For `20260821-2025__agusa_srj_bifoa_v3w30_addw001_currentmap_s0_10k`, all 21
metric steps (`1, 500, ..., 10000`) have a matching step-specific mapping JSON.
The current-map and run-start-map recognition/arithmetic curves begin to differ
at step 2000, providing a runtime check that evaluation consumed the refreshed
mapping rather than a stale copy.

### Adaptation curve panels

#### 1. Label-free validation objective

- `combined objective` is the objective used for checkpoint selection:
  prediction-direction arithmetic plus whichever OOD reconstruction terms are
  enabled by the arm.
- `prediction direction` is MSE/L1 between the predicted VQ embedding and the
  detached VQ embedding of observed `x_c`.
- `OOD self recon` reconstructs each OOD fragment from its own content code and
  detached style.
- `predicted-image recon` decodes the predicted addition code with target style
  and compares it with `x_c`.

These metrics do not use a label mapping. The plot suppresses inactive all-zero
components and suppresses `prediction direction` when it is exactly identical
to `combined objective`.

#### 2. OOD recognition

Let `q_t(x)` be the current VQ index, `m_t^src` the freshly estimated source
`code -> label` mapping, and `m_0^src` its run-start version.

```text
current-map accuracy = mean[ m_t^src(q_t(x)) == label(x) ]
run-start-map accuracy = mean[ m_0^src(q_t(x)) == label(x) ]
```

`A-U current map` and `A-Z current map` measure whether current source semantics
transfer to unseen styles. `A-U fixed map` measures whether the original atom
identities still transfer. Labels are diagnostic only.

#### 3. Seen-source recognition reference

- Source A-U/A-Z current-map recognition evaluates held-out seen-style pages
  using the current source majority mapping.
- Source A-U/A-Z run-start-map recognition uses the fixed initial mapping.
- These curves expose source retention and provide a same-scale reference for
  OOD recognition. They are not a guaranteed OOD upper bound.

#### 4. OOD addition accuracy

- `number (current source map)` decodes the predicted atom with `m_t^src` and
  compares it with the arithmetic target label `c`.
- `number (run-start map)` performs the same test with `m_0^src`.
- `observed-target exact code` checks whether the predicted atom id exactly
  equals `q_t(x_c)`. It uses no label mapping and measures current perceptual
  target-code consistency. Collapse can inflate it, so it must be read beside
  active-code, MLCCR, and oracle metrics.
- `LMCA (ideal encoder)` replaces all three image encodings with the current
  source label-majority codes before applying the operator. It isolates
  operator compatibility from image-level encoding errors.

Current-map number accuracy and LMCA refresh their source mappings before every
eval; run-start number accuracy is deliberately fixed; exact-code accuracy is
mapping-free.

#### 5. Training auxiliary losses and schedule

- `c-target direction (train)` is the weighted target-direction MSE/L1 from the
  current training minibatch. Its prediction input is detached, so this branch
  updates the `c` encoder path rather than the operator.
- OOD self-reconstruction and predicted-image reconstruction are weighted
  training-minibatch losses.
- `target-gradient weight` is the scheduled multiplier `w(t)`.

These are optimizer diagnostics, not validation metrics, and use no label
mapping. Inactive all-zero curves are hidden.

#### 6. OOD semantic separability

- `OOD Hungarian accuracy (fragments)` builds the current OOD code-by-label
  contingency table and refits a Hungarian bijection at every eval. It measures
  separability while ignoring atom identity.

Its denominator is OOD image fragments. It is plotted alone so it cannot be
mistaken for a code-level mapping agreement rate.

#### 7. Cross-domain majority semantics

- `OOD vs current source` independently estimates the OOD local
  `code -> majority label` mapping and compares it with `m_t^src` by code id.
- `OOD vs run-start source` compares that same freshly estimated OOD mapping
  with `m_0^src`.

Both use codes, rather than fragments, as observations. They are
alignment/identity metrics, not recognition or separability accuracies.

#### 8. Source atom-identity retention

- `exact assignment retention` compares every fixed source-validation
  fragment's current atom id with its run-start atom id. It uses no majority
  mapping and is sensitive to any code permutation.
- `majority-map retention` compares the freshly rebuilt source
  `code -> majority label` mapping with the run-start mapping by code id.

#### 9. Source semantic health

- `Hungarian accuracy (fragments)` refits a one-to-one assignment on current
  source validation encodings at every eval. It is permutation-invariant.
- `MLCCR A-U/A-Z` checks the round trip
  `label -> current majority code -> current majority label` for 21 or 26
  balanced labels.

The source panels separate exact image-level identity, code-level majority
identity, fragment-level semantic separability, and label-level round-trip
health rather than overlaying all four units.

`baseline.json` evaluates OOD and seen-style pages before optimization.
`adaptation_summary.json` stores baseline/final metrics, per-style results,
per-page paired-bootstrap records, retention deltas, and frozen-component drift.
OOD test is read only at step 0 and final; periodic rows use OOD validation.

`vis/adaptation_curves.png` uses a 3-by-3 layout:

1. Combined label-free validation objective and active component objectives.
2. OOD A-U/A-Z recognition under current and fixed source mappings.
3. Held-out seen-source A-U/A-Z recognition under current and run-start maps.
4. OOD image-based addition accuracies plus ideal-encoder LMCA.
5. Target-gradient weight and active OOD reconstruction losses.
6. OOD Hungarian semantic separability, with fragments as observations.
7. OOD/source current and run-start majority-semantic agreement, with codes as
   observations.
8. Source exact-assignment and majority-map identity retention.
9. Source Hungarian semantic separability and MLCCR A-U/A-Z health.

Panels 2 and 3 expose the target/source recognition gap. Panels 6 and 7 keep
fragment-weighted separability separate from code-weighted cross-domain
alignment. Panel 4 measures the operator under both mapping interpretations. A
healthy adaptation should improve current-mapping arithmetic
without silently trading away fixed identity, separability, or source health.
Inactive zero-valued loss components and duplicate objective curves are hidden;
missing fields in historical metrics are omitted, so old runs remain plottable.

`vis/loss_curves.png` is shared by AGUSA adaptation and dual-stream joint
training. Its responsive grid separates losses that were previously compressed
into one total:

1. Raw source/V3 total loss for the optimization batch and validation pages.
2. Raw source/V3 reconstruction component.
3. Training-batch V3 `content/style/sample/fragment` losses and their unweighted
   sum, `v3_structure_loss`.
4. Validation V3 `content/style/sample/fragment` losses and the same sum.
5. VQ commitment loss for the V3 training batch and validation pages.
6. Addition code-prediction loss: MSE/L1 prediction and target directions for
   AGUSA, or hard-VQ CE for AOST.
7. Direct addition-triplet self-reconstruction for train/eval when enabled.
8. OOD triplet V3 structure sum and its `content/style/sample/fragment`
   components when enabled.
9. Weighted source-V3, code-prediction, reconstruction, and triplet-structure
   top-level components that are actually added together.
10. Total optimizer loss.

Raw losses answer "how well does this branch satisfy its objective?" Weighted
optimizer components answer "how much does this branch contribute numerically
to the objective being differentiated?" If a raw branch loss is `L_i` and its
outer config weight is `w_i`, the weighted curve is `w_i * L_i`. For example,
the run with source weight `30`, target-VQ CE weight `.01`, triplet
reconstruction weight `1`, and triplet structure weight `.1` optimizes

```text
optim_loss
  = 30 * optim_source_v3_total_loss
  + .01 * optim_target_vq_ce_loss
  + 1 * optim_triplet_self_recon_loss
  + .1 * optim_triplet_v3_structure_loss
```

`Total optimizer loss` is exactly this sum for the current sampled training
batch. It is neither a validation mean nor a moving average, so its curve is
expected to be noisier than validation objectives. In target-VQ-CE-only runs,
`optim_weighted_arithmetic_loss` and
`optim_weighted_target_vq_ce_loss` describe the same contribution. The weighted
panel therefore plots only the top-level arithmetic term; the raw CE remains in
the code-prediction panel. The total is still added exactly once.

`v3_structure_loss` is the exact `v3_loss` returned by the original V3 loss
implementation: `content_loss + style_loss + sample_loss + fragment_loss`. For
adapted V3 variants, `cross_batch_loss/cross_frag_loss` are additionally exposed
under the normalized `sample_loss/fragment_loss` names. Later exactly-overlapping
loss curves also use non-solid line styles.

`triplet_self_recon_loss` always means that each observed `a/b/c` image is
decoded from its own encoder-produced hard content code and its own style
embedding. It never means decoding `pred_vq`. The no-reconstruction arm records
zero in the schema and omits the inactive panel/curve from the figure.

`triplet_v3_structure_loss` applies the original V3 structure geometry to the
same sampled OOD triplets. Because all three images share a style, one triplet
is treated as a three-fragment sample. Its exact definition is

```text
triplet_v3_structure_loss
  = triplet_v3_content_loss
  + triplet_v3_style_loss
  + triplet_v3_sample_loss
  + triplet_v3_fragment_loss
```

It excludes reconstruction and VQ commitment. In particular, a zero style or
fragment term means that hinge ratio already satisfies the V3 margin; it does
not mean the branch was disabled. When `triplet_v3_structure_loss_weight > 0`,
the renderer keeps such an all-zero component and labels it `identically 0`.
This is why the 2026-08-28 triplet-structure run now shows all four terms: its
missing-looking term was `fragment_loss`, which was computed but remained zero
throughout train and validation. The statistic differs from source page V3 loss
because it sees three arithmetic-correlated fragments rather than all 26
letters. It should therefore be interpreted as a local same-style regularizer,
not an unbiased estimate of page-level V3 health.

## AGUSA Checkpoint-Level Post-hoc Evaluation

`scripts/posthoc_agusa.py` compares three states without selecting on OOD test
accuracy:

- `initial`: source V3 epoch 165 plus frozen Teacher A.
- `best`: the run's existing `best_1.pt`, selected by its label-free validation
  objective.
- `final`: `latest.pt`.

For every state, the evaluator first re-encodes balanced source pages and
independently rebuilds all three mappings used downstream:

```text
source code -> majority label       OOD recognition and LMCA output labels
source label -> majority code       LMCA canonical input/target atoms
source Hungarian code <-> label     reconstruction-grid encoder annotations
```

No initial mapping is carried into `best` or `final`. This is essential when
the encoder is trainable even though the codebook is frozen: atom assignments
can change without the codebook vectors moving.

### OOD recognition grids

The absolute grids have rows `A-Z + Overall` and columns
`pink/salmon/gold/lime/cyan/magenta/gray/peru + Overall`, hence shape `27x9`.
Each atomic cell contains all 256 OOD-test images for one style and letter. The
prediction is the current source majority label of the image's current VQ code.
The Overall row and column are recomputed from summed correct/total counts; they
are not arithmetic means of already-rounded cell accuracies. Evaluation aborts
if the atomic cells are not balanced. Difference grids show `best-initial` and
`final-best` with a shared symmetric muted red/green scale across all evaluated
runs.

### LMCA pair grids

LMCA removes image-level encoder errors and asks whether the frozen operator
computes on the current source label-majority atoms. For every one of the 231
ordered relations `(a,b,c)` with `a,b in A-U` and `a+b=c<=U`, it feeds the
current majority atoms for `a` and `b` to the plus-net and requires the predicted
atom to equal the current majority atom for `c`. Both `(A,B)` and `(B,A)` remain
in the grid. Missing label-majority atoms count as wrong. A red `C->C*` cell
means the predicted atom is not the target majority atom even though that
different atom's own majority label is also C.

### Reconstruction grids

A fixed seed (`20260827`) chooses one OOD-test fragment for each of 26 letters
and eight unseen styles. The same 208-image manifest is reused for every run and
checkpoint. Each reconstruction uses that image's current hard content atom and
current style embedding with the current decoder; the plus-net is not involved.
`enc:X` reports the content atom under that checkpoint's current source
Hungarian assignment. A wrong `enc:X` with a reconstruction resembling X points
primarily to encoder assignment; a correct `enc:X` with a poor image points more
toward decoder/style reconstruction.

### Source-replay reconstruction audit

`scripts/audit_reconstruction_domain.py` renders the same `initial`, `best`,
and `final` comparison on an arbitrary page domain. By default it uses the
run's balanced `source_replay_val_dir`, so it tests styles that were already
seen during V3 pretraining rather than OOD colors. Each reconstruction still
uses the image's own hard content atom and its own style embedding:

```text
image -> V3 encoder -> (content VQ atom, style embedding) -> V3 decoder
```

For the 2026-08-28 target-VQ-CE plus triplet-structure run, source originals
retain the expected black/blue/green/red/teal/purple/orange/brown colors, while
the source reconstructions are already predominantly gray/sepia at the initial
checkpoint and become paler at the adapted checkpoints. A separate style
ablation confirms that replacing the inferred style vector by zero or by
another sample's vector changes the decoder output and worsens MSE. Therefore
the style vector is passed to and used by the decoder, but the learned V3
reconstruction does not preserve color hue faithfully.

This distinction matters: low full-image MSE can mostly reward white
background, glyph shape, and denoising. It does not by itself prove that the
decoder learned the semantic color component of style. Triplet reconstruction
in these runs should consequently be interpreted as a perceptual anchor, not
as evidence that the model learned to render the unseen palette.

The canonical output root is
`runs/posthoc/20260827_onward/`. Each run contains 11 PNGs plus raw state JSON,
cell-level recognition CSV, and pair-level LMCA CSV. Root `summary.csv` and
`index.md` provide the checkpoint-level overview.

### AGUSA prediction-objective diagnostics

AGUSA can use one of two mutually exclusive arithmetic objectives:

- `embedding_distance`: compare `pred_vq` with the observed target atom
  `c_vq` using separated MSE/L1 prediction and target directions. This is the
  original BiFOA objective and can send a separately weighted gradient into
  the `c` encoder path.
- `target_vq_ce`: let frozen Teacher A produce 26 logits from the current
  `a/b` atoms and minimize `CE(logits, k_c)`, where `k_c` is the current VQ
  index of observed image `x_c`. The integer index is a non-differentiable
  target, so gradients pass through logits into only the `a/b` encoder paths.

`optim_target_vq_ce_loss` and `val_target_vq_ce_loss` are raw CE values.
`optim_weighted_target_vq_ce_loss` is the quantity actually added to the
optimizer objective. In MSE-only ablations, raw `optim_pred_l1_loss` may still
be reported as a diagnostic distance, but `plus_l1_loss_weight: 0` guarantees
that it contributes no gradient or loss.
## Adaptation Visual Checkpoints

Every OOD adaptation run now writes three synchronized diagnostic families from
a fixed subset of balanced OOD validation pages:

- `ood_reconstruction_<tag>.png`: each observed fragment is encoded into its
  current hard content atom and style embedding, then reconstructed by the
  current decoder. It does not decode the plus-net prediction.
- `ood_addition_<tag>.png`: fixed same-style `a+b=c` examples show the two
  inputs, observed target, and the image decoded from the frozen operator's
  predicted atom plus the target fragment's style.
- `ood_code_match_<tag>_{current,fixed}.png`: row-normalized content
  confusion under the checkpoint's current source mapping or the immutable
  initial source mapping.

Tags are `baseline` before the first optimizer update, `step_XXXXXXXX` every
configured `adaptation_visual_interval` training steps (and at the final
step), and `best_step_XXXXXXXX` for `best_1.pt`. The same OOD pages and
addition examples are reused across all states.

The code-match title reports:

```text
matching rate = trace(confusion) / sum(confusion)
```

Rows are true symbols and columns are mapped predictions. Therefore a fully
diagonal matrix has matching rate `1.0`. This is ordinary recognition under
the named mapping, not Hungarian oracle one-to-one accuracy. Raw page paths,
cell assignments, reconstruction MSE, sampled addition equations, and both
matching rates are stored in `ood_visuals_<tag>.json`.

For old runs, `python -m scripts.render_adaptation_visuals --run-dir ...`
can backfill baseline, `best_1.pt`, and `latest.pt`. Intermediate steps can
only be reconstructed if their V3 checkpoints were retained; mapping JSON alone
does not contain encoder or decoder weights.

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

## Native codeRecon Adaptation Losses

The RANK2 adaptation pair (2026-10-10) uses continuous native-content prediction
and nearest-VQ STE, not target-VQ CE. `optim_pred_commit_loss` is raw
`MSE(pred_raw, stopgrad(pred_vq))`; `optim_weighted_pred_commit_loss` multiplies
it by the absolute `pred_commit_loss_weight`. It is already inside weighted
arithmetic, so do not add it a second time when checking `optim_loss`.

With `target_grad_weight=1`, prediction and target MSE directions together have
the gradients of one non-detached MSE. Their logged scalar sum is twice a single
MSE. `val_objective` continues to count prediction distance once, then adds
weighted commitment and the active OOD reconstruction/structure components.
It is therefore not expected to equal the current optimizer batch total.

Rank-regularized source replay now reports `optim_source_v3_rank_loss`,
`optim_source_v3_weighted_rank_loss`, and `optim_source_v3_rank_effective_rank`
(and `source_val_*` counterparts). The rank term is already inside source V3
total. OOD triplet structure remains the four-term content/style/sample/fragment
sum and does not include rank. The loss plot separates raw prediction commitment
and source rank panels from the additive top-level weighted components.

## OOD Foreground Color Curves

With `adaptation_visual_foreground_metrics=true`, `ood_foreground_color_curves.png`
summarizes the same fixed reconstruction pages at baseline, every visual step,
and the loss-selected best (star markers). These are 8 pages / 128 HEX fragments,
not full-validation results, and never enter loss or checkpoint selection.

The protocol reuses VVI `utils/foreground_color.py`. Convert observed input and
unclipped reconstruction from [-1,1] to RGB [0,1] coordinates; estimate background
by the per-channel median of the input's outer 2-pixel border. Non-border pixels
whose maximum channel difference from that background exceeds .15 are foreground.
At least 16 pixels are required; otherwise the fragment is excluded, not scored
as zero. JSON records valid/invalid counts, mask coverage and output-range errors.

`foreground_rgb_mae` averages absolute RGB residual over that mask and channels.
`foreground_chroma_rmse` subtracts each residual pixel's channel mean, then takes
its masked RMS. It reduces common-channel brightness effects but is not hue-angle
error or CIELAB DeltaE. Fragments receive equal weight, with overall and per-style
curves. The input-derived mask can be affected by noise/low contrast, and both
metrics also respond to incorrect shapes; inspect code annotations and images
alongside them. The full protocol is embedded in each `ood_visuals_*.json`.
## V3-only Fine-tuning Visualization Note (2026-10-20)

For `src.finetune_v3`, `adaptation_curves.png` includes a true step0 OOD-val
baseline. OOD recognition uses current source-majority mapping recomputed at
each evaluation; the dashed run-start-map curve measures identity retention.
The y-axis is `[max(0, baseline OOD-val recognition - 0.3), 1]`. Red downward
boundary markers identify current-map observations below the displayed range.
The shared AGUSA plotter uses the same baseline rule. Full numerical values
remain in metrics; the axis does not clip stored measurements.

There is no addition operator in these runs, so the addition panel is replaced
by source/OOD active-code and usage-perplexity curves. No LMCA or arithmetic
accuracy is invented. Source semantic health retains held-out Hungarian
one-to-one, MLCCR over the configured symbol domain (16 for HEX), current/fixed
recognition, assignment agreement and source-majority identity retention.
Source data never contributes a training gradient or BN update.

`loss_curves.png` separates OOD train-batch, OOD validation and source validation
full V3 totals/reconstruction/structure/commitment. Both train and validation
structure panels show all four components and their sum, including zero lines.
The weighted panel contains only disjoint terms: reconstruction with1,
content/style/sample/fragment with configured structure coefficient (default1),
and commitment with0.1; their sum equals optimizer loss.
Native commitment may be zero with a frozen quantizer; this is not an omitted
metric. There is no extra rank or arithmetic loss.

Reconstruction and current/fixed code-match figures cover both domains at
baseline, each configured visual interval, final and selected best. Match
titles give diagonal/total rate. Fixed-page foreground-color curves are
diagnostic samples, not full-test color estimates. `per_style_recognition.png`
reports held-out recognition by style. Checkpoint selection uses only OOD
validation active V3 objective; test recognition is diagnostic only.

### V3-only Triplet Inputs (2026-10-21)

When `finetune_input_mode` is `same_style_triplet` or `random_style_triplet`, `optim_ood_v3_*` and `val_v3_*`
refer to three-fragment input samples, not full pages. The validation triples
are fixed by `finetune_triplet_eval_seed` and saved in `validation_triplets.json`.
`val_objective` includes only the arm's active terms; best selection never uses
recognition or the separate complete-page health loss.

`optim_structure_weight=0` means all four weighted structure components are0;
the raw content/style/sample/fragment losses and their sum can still be nonzero.
The structure plot titles display the weight explicitly. Native commitment
remains weighted0.1 in both arms. No addition model or arithmetic loss exists.
`optim_batch_samples`, `optim_input_fragments`, and `optim_image_count` record
the actual training sample count, fragments per sample and image-slot count.
Triplet repeats count as separate slots, not distinct images.

Recognition and source semantic health still use every symbol in full pages,
with refreshed source mapping and balanced label counts. Source validation
loss always uses original full V3 weights. `ood_full_page_v3_*` provides the
same complete-page objective as a cross-run health reference. The loss figure
also plots its reconstruction MSE beside triplet validation reconstruction.
Do not compare raw total validation loss across different active objectives as
if it were a shared success criterion; compare recognition, rendering and health.

Random-style triplets independently select the page/style of each observed
operand/target image. Their fixed validation manifest contains three paths
per sample. These are different crops from same-page triplet validation;
full-page OOD/source metrics remain the common cross-mode comparison.
Mixed-style raw structure values are logged for schema continuity, but are
not valid shared-style health objectives and have weight0. Full-page structure
diagnostics still have their original V3 interpretation.

### Matched Frozen-Operator Fine-tuning

`v3_frozen_operator_ood` keeps the same V3 fine-tuning optimizer/BN/data path
and adds frozen codeRecon using the same encoded image triple. Its controls
are the corresponding `v3_only_ood` subset runs, not old AGUSA recipes.

- `optim_ood_v3_total_loss` is still only reconstruction + native image commitment
  (plus configured structure, zero in the mixed-style runs).
- `optim_pred_mse_loss` / `optim_target_mse_loss` are numerically equal raw MSEs
  with different detached sides. `optim_pred_direction_loss` and
  `optim_target_direction_loss` include their weights. Their sum is
  `optim_weighted_arithmetic_loss`; adding it to V3 total gives `optim_loss`.
  No prediction commitment is added; `optim_pred_commit_loss` is diagnostic.
- `val_objective` deliberately retains the unchanged V3-only loss selector.
  `val_combined_objective` also includes weighted arithmetic and is plotted as
  diagnostic only. Accuracy, LMCA, and test labels never select best.
- `val_addition_*` uses the fixed image-triplet validation manifest (128 draws
  in the H21 configs), not the same-style visualization grid. Current number
  accuracy uses the source mapping refreshed for this state; exact-code compares
  against the currently encoded observed c. `val_label_majority_code_accuracy`
  is current LMCA on all136 HEX ordered pairs, including missing mappings as
  errors. It helps detect loss of compatibility with a frozen operator after
  semantic code remapping. Counts/unique pairs are recorded explicitly.
- `optim_arithmetic_to_v3_grad_ratio` divides the encoder gradient norm from
  weighted arithmetic by that from the V3 objective on the same logged batch,
  before optimizer step. It is a diagnostic, not a gradient cap. It uses retained
  graphs without a second image forward/BN update. Teacher gradients and full
  teacher/VQ state drift must be exactly zero; violations abort the run.

The original source/OOD recognition, reconstruction and mapping health remain.
Loss plots separate V3 totals, arithmetic directions, weighted components and
gradient ratios. Baseline/best/final and periodic image bundles also include
same-style illustrative addition; these examples do not define the mixed-style
metric sampling protocol.
## New-content SSCE Metrics

`src.finetune_content` evaluates old `0-9/a-f` and new `A-F` as22 distinct
visual classes. This is not OOD-color accuracy and has no addition metrics.
Before every evaluation, it recomputes a **joint label x code contingency table**
on balanced TRAIN calibration pages: every label has the same image count and
eight-style composition. Labels never enter model optimization or KMeans init.

- `new_accuracy`, `old_accuracy`: held-out recognition using the CURRENT joint
  calibration code-majority label. Wrong-domain predictions count as errors.
- `new_hungarian_accuracy`, `old_hungarian_accuracy`: use one shared22-class
  Hungarian assignment fitted on that calibration table, not two separate maps.
- `joint_oracle_one_to_one`: Hungarian rematching on the balanced held-out
 22-class table; permits permutation but never one atom serving two labels.
- `new_oracle_one_to_one`, `old_oracle_one_to_one`: domain-only rematching.
  Auxiliary only: both can be high even when new and old share the same atoms.
- `mlccr_new/old/all`: calibration label-majority-code -> code-majority-label
  round-trip consistency for6/16/22 labels, respectively.
- `old_fixed_old_accuracy`: old recognition under the expanded initialization's
  joint code-majority mapping. This is explicitly an identity-retention probe,
  not the primary current-map recognition metric.
- `new_atom_fraction`: fraction of domain images assigned to appended indices
 16-21. These indices are not reserved for new labels; usage alone is not success.
- `old_atom_l2`, `new_atom_l2`: mean displacement of original16/appended6 atoms
  relative to the shared expanded initialization. EMA counters are not included.

`vis/content_curves.png` separates new recognition, old retention, joint health,
validation reconstruction, code usage and atom drift. `vis/loss_curves.png`
shows each raw V3 term even when zero, reconstruction/commitment, weighted
new/replay components and optimizer total. `val_objective` is ONLY new-domain
validation reconstruction MSE, a common label-free checkpoint selector across
all four arms; it is not the full training loss. `baseline` is after common
K16->K22 initialization but before any optimizer update.

Full-test SSCE results use256 pages per style in EACH domain:32768 old and12288
new fragments,2048 per label. Do not compare this old subset's accuracy directly
to older160000-image full-source test results without reevaluating the same pool.
Research gates and protocol: [RQ5](research/directions/RQ5_NEW_CONTENT.md).

### Joint Old/New Visuals and Unused Codes

Old/new evaluation is unconditional: `source_replay_enabled` controls training
only, not which domains are measured. Baseline, periodic, selected-best and
final bundles include:

- `joint_code_match_<tag>.png`:22 true glyphs x22 **physical code IDs**,
  row-normalized on balanced validation data. Separators mark old/new glyphs
  and the original/appended slots. Slots are NOT reserved for those glyphs.
- `joint_code_usage_<tag>.png`: stacked old/new image assignment counts for
  all22 slots. An unused code means zero assignments in this specified pool;
  this does not prove it is unused in training or a larger test pool.
- `joint_reconstruction_<tag>.png`: all22 glyphs x8 colors, with original and
  own-content/own-style reconstruction side by side. It is produced even
  without replay. Labels show actual code ID and current calibration majority.
- `codebook_reconstruction_<tag>.png`: decode EVERY atom directly, including
  unused ones. Each color's style is the mean raw style encoding of one fixed
  old-validation page, shared across all atoms within this checkpoint. Page
  choices remain fixed; style vectors can change with the encoder. This is a
  decoder/codebook probe, not a recognition score or observed-image recon MSE.

Per-domain `*_confusion_*` axes are predicted SYMBOLS, not code IDs. The old
extra `?` column was an unmapped-label bucket, never a23rd VQ atom. It is now
hidden when empty, and explicitly called `unmapped` otherwise. A blank symbol
column can instead mean that no code has that majority label. This differs
from an unused physical code: several atoms can share a majority label.

JSON payloads additionally report `joint.unused_code_indices/count`,
`old_slot_active_codes`, `new_slot_active_codes`; new-run metrics prefix these
scalar fields with `joint_`. Figures use the validation pool; acceptance tables
explicitly label full-test quantities. Historical metrics/checkpoints are not
rewritten. The2026-11-01 post-hoc audit refreshed mappings and backfilled
baseline/best/final figures for the four SSCE runs, without optimization.
# Overcomplete Codebooks: K Greater Than Content Count

Effective from 2026-11-01 for newly evaluated states. Historical recorded
Hungarian results are preserved, not rewritten into purity numbers.

For K physical atoms and L configured content classes, if K>L, evaluation uses
**code purity** and **current-majority recognition** as primary semantic
metrics. A single class may legitimately occupy multiple pure atoms. The
rectangular Hungarian algorithm is mathematically valid, but selecting one
atom per class penalizes these aliases and is NOT the success criterion here.

With held-out count table N[y,k], code purity is `sum_k max_y N[y,k] / N`.
It chooses each atom's dominant class on that same held-out set. Recognition
instead uses a mapping freshly estimated on independent balanced TRAIN
calibration pages, then evaluates `sum_k N[m_cal(k),k] / N` on validation/test.
An absent calibration atom is unmapped and its test images are incorrect.
Test labels never select checkpoints or optimize the model. Purity is an
oracle-like diagnostic, not a replacement for out-of-sample recognition.

For SSCE, calibration and joint evaluation retain all22 true classes even with
K32; new6/old16 are reporting subsets of that shared inventory. Report their
recognition and purity separately AND jointly. High per-domain purity can hide
an atom shared between an old and a new glyph; joint purity reveals that.
MLCCR, active atoms, usage perplexity and original identity retention remain
auxiliary. A change of code ID alone is not semantic failure, while loss of
old current-majority recognition or joint purity is meaningful.

When K>L, `hungarian_accuracy`, `oracle_one_to_one[_accuracy]` and canonical
Hungarian mappings are `null`/blank (not0). Plots omit these curves and use
purity/recognition instead; post-hoc reconstruction labels use current-majority
mapping, explicitly marked as such. General V3 diagnostics no longer require
a square table; the AOST supervised canonical-bijection protocol still requires
K=L and must not silently switch objectives. K<=L keeps its previous scores.
The inventory size is the declared label axis, not the number of active atoms
or the number of labels present in a particular minibatch.
