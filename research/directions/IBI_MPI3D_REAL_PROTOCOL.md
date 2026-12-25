# MPI3D-Real pilot for IBI

**2026-12-25 · RQ6 / IBI-T1 · Protocol only.** The physical images and
factor index are staged. Split manifests, model training and evaluation are
pending. This document specifies the proposed first experiment under the
[IBI research plan](RQ6_INDUCTIVE_BIAS_PERSISTENCE.md).

## Question and primary contrast

Does the way a model learned **shape and object color** predict how it adapts
to two new object colors when it sees only half of their combinations with
familiar shapes? Use the same ResNet-18 autoencoder and two invertible source
labelings. Compare the change in shape recognition on withheld combinations
after identical reconstruction-only training. Separately ask whether the
decoder can combine visible donors to produce the missing pairs.

MPI3D-Real changes the data, image geometry and factor cardinalities relative
to HexDigits. Make comparisons **within** MPI3D. These photographs cover a
controlled apparatus and the same physical objects across poses. The study
cannot establish transfer to new shape classes or new physical instances.

## Data and split contract

Use `/home/xuanjie.liu/Projects/data/MPI3D-Real/` on student-lab.
[Staging job 417516](../../experiment_records/ibi_r18_hex_20261224.json)
verified the archive and generated `READY.json` and `factors.npy`. Check their
identities against the [staging manual](../../../variance-versus-invariance/manuals/mpi3d_real.md)
and the receipt before generating any splits. Memory-map the physical
`mpi3d_real.npz` read-only. Keep the original 64 × 64 RGB images.

Use zero-based IDs in the staged C-order index. In order, the columns are
object color (6), object shape (6), object size (2), camera height (3),
background color (3), horizontal position (40) and vertical position (40).
The last five columns form the nuisance tuple. Each shape–color cell has
28,800 distinct tuples. Verify the color and shape mapping on a labeled
contact sheet before training. A row-index round trip alone checks ordering
arithmetic, leaving the visual semantics unverified.

### Factor support

- All six shapes are familiar. Shape ID `c` runs from 0 through 5.
- Source object colors are IDs `[0, 1, 4, 5]` in that order. Remap them to
  `s = 0…3` for source supervision. Reserve object colors 2 and 3 (red and
  blue per the staged index) exclusively for the target domain.
- Mask A exposes red with shapes `{0, 1, 3}` and blue with `{2, 4, 5}`.
  Mask B reverses those assignments. Each model sees all six shapes and
  both new colors during adaptation. Each shape occurs in exactly one new
  color and each color occurs with three shapes. Keep background color
  fully crossed throughout. The masks mix even and odd shape IDs.

There are only two target colors. Any half-coverage mask with these margins
has two disconnected components. A random reassignment still has this
property. For a coverage control, expose all 12 pairs with half as many
poses per cell and score the same six targets per mask. Rotate the OOD
color pair to `[0, 1]` and `[4, 5]` in later replications, retraining the
sources each time on the sorted complement. Color-pair rotations require
separate source training and are outside the first pilot.

### Pose partitions

Before applying the masks, group each horizontal–vertical grid into 5 × 5
tiles. Let `k = (floor(horizontal / 5) + floor(vertical / 5)) mod 8`.
Every image in a tile, across all shapes, colors and nuisance settings,
has the same partition. Each value of `k` contributes 200 positions, five
per horizontal coordinate and five per vertical coordinate. Cross each
position with all 18 size × camera × background settings. No sampling
depends on an image's appearance or a model score.

| Partition | k | Images per cell | Source (24 cells) | Visible target (6) | Hidden target (6) |
|---|---|---:|---:|---:|---:|
| Source training or adaptation | 0–3 | 14,400 | 345,600 | 86,400 | 86,400 sealed |
| Validation | 4 | 3,600 | 86,400 | 21,600 | 21,600 sealed |
| Independent evaluator fit | 5 | 3,600 | 86,400 | 21,600 | 21,600 |
| Final test | 6–7 | 7,200 | 172,800 | 43,200 | 43,200 |

Counts sum to 1,036,800 per mask. For the full-coverage control use
`k = 0, 2` for OOD training, giving 7,200 images × 12 cells, with the same
shape and color counts and update budget. This changes per-cell pose
coverage. Report it separately. Adjacent positions can remain very similar
across tile edges. Repeat terminal metrics on test tile interiors
(`horizontal % 5` and `vertical % 5` both in `{1, 2, 3}`, 2,592 images per cell).

Generate sorted row-ID manifests for each role, mask, target and donor.
Record the archive/index digests, code revision, mask assignments, counts,
and SHA-256 of each manifest. Check exact coverage, disjoint row IDs,
unseen combinations, nuisance histograms and cross-partition exact RGB
duplicates. Investigate duplicate or conflicting labels before release.
The two masks are independent runs with intentionally overlapping test
rows. Neither model may inherit weights or statistics from the other.

## Source models

Use the [HexDigits ResNet-18 design](../../../variance-versus-invariance/ibi_resnet/model.py)
with a 256-dimensional representation split 128 + 128. Change the decoder
seed grid from 3 × 2 to 4 × 4 for four upsampling stages. Adjust output
heads to the following class counts. Train from scratch on MPI3D.

| Arm | Targets in addition to RGB MSE | Purpose |
|---|---|---|
| Factorized | `c` from the first half and `s` from the second | Color label meaning is constant across shapes |
| Entangled | `c` from the first half and `(s + c) mod 4` from the second | Same head sizes, losses and label information, with shape-dependent color meaning |
| Content, secondary | `c` from the first half | Remove color supervision |
| Joint, secondary | `4c + s` from the full vector | Combine both labels in one 24-class task |

Run the primary pair first. Keep identical initial weights, sample order
and optimizer settings within a seed. Use mean RGB MSE on inputs scaled
to `[-1, 1]` and unit-weight CE per active head. Shuffle individual images
without replacement each epoch. Use no augmentation or grouping. Use
AdamW with weight decay 0.01 and cosine LR 3e-4 to 3e-5 over 100 epochs of
675 batches × 512 images (67,500 updates). Confirm that batch size fits
on the target GPU in a smoke run before registration.

Start the primary transfers from completed epoch 100. Preserve step 0,
steps 1, 10, 25, 50, 100, 250 and 500, epochs 1–10 and every fifth epoch
through 100 for timing studies. Keep a separate recovery state. Report
source validation reconstruction, each arm's own classification accuracy,
true-factor readouts from both halves, and donor controls. Document unequal
source difficulty and weak disentanglement. Never select ages using target
performance.

## Adaptation and controls

Start a fresh copy per mask and source. Remove the heads, reset the optimizer,
and update encoder, decoder and BN using only per-image RGB MSE on visible
training images. Draw 512 images independently with replacement per update.
Use AdamW, constant LR 1e-4, weight decay 0.01, 10,000 steps. Exclude labels,
pairs, grouped batches, replay and teacher losses. Hash the draw sequence
and match it across arms within a mask. Use independent RNG streams for
training and diagnostics.

Record step 0 and every 250 updates. Only visible validation MSE can select
a secondary checkpoint, breaking ties toward the earlier step. Evaluate the
fixed 10,000-step endpoint regardless of validation rank. Keep test images
and evaluator parameters outside the training process. Compare to untouched
weights and a separate BN-only copy that sees the same adaptation batches
without gradients. In the mechanism follow-up, freeze the encoder including
its BN statistics and train only the decoder. Recheck step 0 after each
intervention.

Use paired source seed 0 and adaptation seed 0 for the pilot. The two masks
share a source and count as repeated measures. For confirmation use fresh
paired source seeds 1–3 initially, targeting 1–5, with adaptation seeds
0 and 1 nested inside each. Aggregate by source seed after averaging over
adaptation seeds and masks. Report each paired estimate and uncertainty
across source seeds. Individual images cannot substitute for independent
pretraining runs.

## Measurements and decision rule

1. **Frozen shape readout.** At each source age fit a six-class ridge
   probe on the entire 256-dimensional vector using source training rows
   only. Subtract the fitted mean vector, divide by the global root mean
   square of centered features (floor 1e-7) and use mean squared
   one-hot error with ridge coefficient 0.01 and an unpenalized intercept.
   Freeze preprocessing and coefficients throughout transfer. Report
   balanced shape accuracy by cell on hidden, visible and old-color test
   data. Also fit source probes for shape and source color from each half.
   Refits measure accessibility only. A source color head has no classes
   for new colors.
2. **Reconstruction and factor use.** Record RGB MSE on the same splits.
   For every hidden test target `(c, color, nuisance)`, take the first half
   from the visible image of shape `c` in the other new color. Take the
   second from a visible image of the target color in a different shape.
   Match all five nuisance values exactly. Average over all three eligible
   color donors per target. Reuse these donor lists for full coverage.
   Report shape, color, joint accuracy, both wrong-donor rates and MSE to
   the real target. Include true images and ordinary self-reconstructions
   as controls. Whole-image MSE can be dominated by background.
3. **Independent image scoring.** After model endpoints are locked, train
   one separate small-stem ResNet-18 with two six-class heads on the 129,600
   calibration images (`k = 5`) across all 36 cells. Use summed CE,
   seed 0, batch 256 retaining the last batch, AdamW with the source LR
   schedule over 25 epochs, final weights. This scorer has seen examples
   of hidden pairs on disjoint poses. It is exclusively for scoring, with
   zero feedback to the AE, its optimizer, probes or checkpoint selection.
   Freeze it across all arms. Publish per-cell real-image confusion and
   self-reconstruction results. Flag image-based conclusions as inconclusive
   if real joint accuracy falls below 90% overall or 80% in any target cell.
   These thresholds are proposed pilot quality checks.

The primary estimate is the **Factorized minus Entangled difference in
step-0 to step-10,000 change in hidden-cell frozen shape accuracy**, in
percentage points, averaged equally over masks. Show raw starting and final
scores, headroom, change in old-color accuracy and visible fit. As a
sensitivity check, compare checkpoints nearest the worse of the two final
visible validation MSEs, using validation alone. Report residual mismatch.

An advantage already present at step 0 can indicate zero-shot transfer.
For evidence of learned preference, look for a consistent positive
difference in improvement across masks and independent sources, robust to
BN-only recalibration and comparable visible fit. If initial scores saturate,
report the limited headroom. Claim independent control of both factors only
when the separate swap evidence supports it. Poor self-reconstruction,
large retention losses and unequal source performance limit interpretation.
One pilot seed cannot establish emergence timing or generality. A subsequent
shared-latent experiment should use the same full-vector probe and omit
half-swaps when no meaningful subspaces are defined.

## Before submission

Register source and transfer settings, run IDs and checkpoint exceptions
in the experiment ledger. Verify manifest counts, memory use, head removal,
BN behavior, matched orders and restart integrity on a Slurm compute node.
Follow the [operation manual](../../operation_manual/README.md) and
[checkpoint review policy](../../../variance-versus-invariance/manuals/ibi_checkpoint_review.md).
Keep dependent files on HOLD. Record receipts, exact paths and digests.
No MPI3D training jobs are part of the current HexDigits launch.
