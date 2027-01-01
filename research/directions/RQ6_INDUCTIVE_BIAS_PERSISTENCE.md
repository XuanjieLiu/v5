# RQ6: Inductive Bias Internalization (IBI)

Registered 2026-11-06 (Asia/Dubai) as IBP; user renamed the direction IBI on
2026-11-19. The filename, historical hypothesis IDs and runs remain stable.
This is the canonical cross-project IBI research plan. VVI owns source
implementation, configuration and run lifecycle:
[audio protocol](../../../variance-versus-invariance/manuals/insnotes_mel_ibp.md),
[active runs](../../../variance-versus-invariance/experiment_log/ACTIVE_RUNS.md).

## When does internalization emerge?

Updated 2027-01-01. The study asks whether a learned factorization changes
the solution selected during subsequent learning. Disentanglement provides a
controlled test of this broader hypothesis. V3, its rank variants, RD and
music are existing evidence and later generality checks. No claim covers
all inductive biases. [Project page](https://ibi-research-lab.duskyhotel4.chatgpt.site/).

### What would count as evidence?

1. **Accessibility.** Score both true factors from both latent halves on
   disjoint examples. Distinguish head accuracy from these common readouts.
2. **Use.** Measure unmodified reconstructions and controlled swaps against
   real-image controls. Track both directions of donor following. A decoded
   output can ignore information that a probe detects.
3. **Subsequent preference.** After discarding supervision, hold the
   adaptation stream and objective fixed. Test whether training changes
   unseen-combination behavior systematically with source supervision,
   conditional on starting behavior, visible fit and old-domain retention.
   Compare to zero updates, BN recalibration and encoder freezing.

The timing hypothesis IBI-T1 predicts that source representation ability
may appear before the corresponding transfer preference. Test both onset
orderings and never declare a lag from a single pair of epochs. Predefine
criteria using pilot validation before confirmatory seeds. Treat a missing
onset as censored, retain nonmonotonic trajectories and show continuous
scores. The 5- vs 100-epoch RD rank reversal under the older protocol is
a motivation. Active source training by itself cannot establish IBI.

### First source batch

[IBI-R18-HEX-S1](../../../variance-versus-invariance/experiment_log/SETTINGS.md#ibi-r18-hex-s1--supervised-source-trajectories)
trains a continuous ResNet-18 AE with 128+128 dimensions on HexDigitsV2.
Each seed-0 arm starts from identical weights, shuffles individual images
in the same order and uses per-image RGB reconstruction. No quantizer,
commitment, page loss, rank penalty or teacher. Labels never feed the
decoder. The first batch comprised source training and MPI3D data preparation.

| Supervision | Head targets for c = 0…15 and s = 0…7 | Comparison |
|---|---|---|
| Content | c from the content half | Is content supervision sufficient? |
| Factorized | c and s from separate halves | Stable color meaning across characters |
| Joint | 8c + s from the full vector | Same information in a single 128-way task |
| Entangled | c and (s + c) mod 8, from separate halves | Same head sizes and invertible labels with character-dependent color meanings |

Factorized vs Entangled is the primary contrast. Joint changes the head
and optimization problem. Content removes color information. Report fit
difficulty, true-factor readouts and source controls before attributing
differences to acquired preferences. Ordinary reconstruction B is a weak
negative control. No decoder intervention assumes a pure factor by design.

Save step 0 and steps 1, 10, 25, 50, 100, 250, 500, 1250, 1875, followed by
each epoch from 1 through 10 and every fifth epoch from 15 through 100.
The 38 model snapshots per arm are held for matched downstream transfers.
The latest full recovery state is distinct. See
[checkpoint review](../../../variance-versus-invariance/manuals/ibi_checkpoint_review.md).
Record path, bytes, SHA-256, dependent experiments and reason per file. After
all related runs and analyses close, designate KEEP or CANDIDATE manually.
HOLD covers dependencies and unreviewed states. Never prune automatically.
Use this same decision policy for legacy V3, RD, audio and V5 artifacts.
Never infer disposability from age, validation loss or filename alone.

### Matched transfers from epoch 100

On 2026-12-25 all four sources ended with exit code 0, 110 finite
validation records each and identical initialization and sampling hashes.
Each source has 38 protected snapshots plus a recovery file. The last age
also minimized validation loss among saved positive ages in all four cases.

| Arm | Final validation RGB MSE | Self joint | Swapped character | Swapped color | Swap joint |
|---|---:|---:|---:|---:|---:|
| Factorized | 0.001851 | 100% | 100% | 93.07% | 93.07% |
| Entangled | 0.001858 | 100% | 100% | 44.19% | 44.19% |
| Content | 0.001848 | 100% | 100% | 12.60% | 12.60% |
| Joint | 0.001879 | 100% | 45.65% | 22.90% | 7.15% |

MSE uses 160,000 validation crops. Output diagnostics use 4,096
held-aside crops and nearest RGB templates from separate pages. The swap
tests recovery of true factors from designated halves. Entangled learns
character-dependent color labels, and Joint has no half-specific target.
The difference measures source behavior. Initial cross-branch probes are
already nearly saturated on the source, so report their limited headroom.

[IBI-R18-FT-S1](../../../variance-versus-invariance/experiment_log/SETTINGS.md#ibi-r18-ft-s1--matched-new-color-adaptation)
crosses these four endpoints with even, odd and connected balanced random
masks. Each exposes 64 of 128 old-character/new-color cells, 256 crops
per visible cell. Use RGB reconstruction only, 510 iid draws × 10,000
steps. Fresh optimizer, no heads or replay. Hold the full-vector character
probe fixed from source validation. Score all 16,384 unseen test crops,
plus visible fit, old-domain retention and controlled swaps. Compare
step-0 to final changes within masks, especially Factorized vs Entangled,
and check a BN-only clone given the first 100 batches. Rank checkpoints
on visible validation MSE only for secondary reports. Preserve full learning
curves and the fixed endpoint even if the validation optimum is earlier.

Keep the parity interaction in view. Both checkerboards are disconnected.
The balanced mask mixes parity within each row and column but also changes
connectivity. Individual masks share source weights and provide no
independent seed replication. Replicate promising results before claims
about generality. Use the [MPI3D-Real pilot protocol](IBI_MPI3D_REAL_PROTOCOL.md)
to test the idea with physical objects. Only protocol preparation has been
authorized for that dataset at this stage.

[Launch receipts](../../experiment_records/ibi_r18_ft_20261225.json) ·
[Final records and BN checks](../../experiment_records/ibi_r18_ft_results_20261225.json) ·
[Interactive curves](https://ibi-research-lab.duskyhotel4.chatgpt.site/#transfer)

### Epoch 100 transfer results and BN controls

All 12 jobs (423591–423602) finished 10,000 updates on 2026-12-25.
The last completed at 16:41:04 Dubai time. Slurm accounting was unavailable.
Exit logs, completion files and training traces agree. Each run has 46
finite evaluations, complete draw and support checks, and 100% real-image
template accuracy. Both current and best-visible-validation files verified
against their indices and remain on HOLD. Source timing and replication
dependencies remain open.

**Decision.** The primary fixed character readout saturates. It gives
insufficient evidence for a Factorized-specific preference. The secondary
swap test shows an additional gain in generating unseen combinations with
the intended colors, consistent across three masks in this paired seed.
The two conclusions have different scope. Neither establishes timing.

All rates below are percentages, averaged equally across the three masks.
Each mask has 16,384 held-out test glyphs. The first table uses the
original endpoint BN state. Swap joint requires both factors from separate
visible donors to be correct.

| Source | Held character 0 / 10k | Swap joint 0 / 10k | Swap character / color at 10k | Old probe / old color reconstruction at 10k |
|---|---:|---:|---:|---:|
| Factorized | 84.19 / 99.99 | 33.49 / 64.86 | 99.91 / 64.93 | 100 / 68.07 |
| Entangled | 86.10 / 100 | 13.70 / 28.80 | 99.39 / 28.87 | 100 / 97.87 |
| Content | 84.76 / 100 | 15.93 / 7.30 | 99.85 / 7.30 | 100 / 72.96 |
| Joint | 82.12 / 99.96 | 5.53 / 9.08 | 47.91 / 22.76 | 98.61 / 92.30 |

The registered Factorized minus Entangled difference in held character
gain is +1.90 percentage points, almost completely accounted for by their
different starting scores. The final visible validation MSEs are 0.001847
and 0.001850. Held self-reconstruction joint scores are 100% and 99.94%.
The difference on swaps comes mainly from color. The output follows the
wrong color, from the character donor, 8.78% vs 37.98% of the time. No
half-specific target was assigned to Joint. A low swap score under this
intervention cannot measure the absence of factor information.

#### Two matched controls

1. On exactly the same first 100 batches, compare full step 100 against
   the original BN-only clone. Swap joint rises by 18.08 points for
   Factorized and 8.95 for Entangled. The 9.13-point difference favors
   Factorized. The analogous contrast on characters is −1.02 points.
2. Post hoc, jobs 424510 (Factorized and Entangled) and 424509 (Content
   and Joint) recalibrated both sets of frozen weights on the same last
   256 visible batches. Start from source running buffers in each case.
   With momentum 0.1 the old buffer coefficient is about 1.93e−12. This
   approximates terminal calibration without replaying 10,000 batches.
   The maximum absolute deviation on rescoring original endpoints was
   below 4e−9. See the [worker](../../../variance-versus-invariance/ibi_resnet/audit_transfer_bn.py)
   and the per-run JSON paths in the results file.

| Source | Recalibrated character, source / final | Recalibrated swap, source / final | Swap gain (points) |
|---|---:|---:|---:|
| Factorized | 95.63 / 99.99 | 44.27 / 65.10 | +20.83 |
| Entangled | 97.02 / 100 | 16.80 / 29.46 | +12.66 |
| Content | 96.66 / 100 | 10.44 / 7.37 | −3.07 |
| Joint | 95.84 / 99.96 | 4.65 / 8.98 | +4.33 |

Paired contrasts below subtract Entangled's change from Factorized's
change in percentage points. All differences use unrounded rates.

| Mask | Character 100 vs BN100 | Character matched terminal | Swap 100 vs BN100 | Swap matched terminal |
|---|---:|---:|---:|---:|
| Checker | −1.52 | +1.20 | +9.08 | +8.49 |
| Reverse | −0.16 | +3.09 | +10.34 | +8.11 |
| Balanced | −1.39 | −0.17 | +7.96 | +7.92 |
| Mean | −1.02 | +1.37 | +9.13 | +8.17 |

**Interpretation.** Most of the swap gap is present before updating
weights. Recalibrated source weights differ by 27.47 points and
recalibrated endpoints by 35.64. Their 8.17-point difference indicates
an adaptation effect beyond statistics-only recalibration in this setup.
The same calibration policy yields different buffers as activations change.
Forcing the source-calibrated buffers into the final models collapses held
self-reconstruction joint accuracy to 51.35% and 76.32%, and swap joint
to 20.19% and 16.29%. This mismatch prevents a clean causal attribution
to weights in isolation. Both affine BN parameters and normalization
during training remain potential mechanisms.

Old-domain generation also matters. The primary pair retained 100% old
character readout and reconstructed characters correctly, yet Factorized
reconstructed old colors much less reliably with target-domain buffers.
Neither permanent forgetting nor free compositional transfer follows.
Prioritize independent paired source seeds, separately freeze running
statistics and affine terms, and re-evaluate with old-domain calibration.
Use a less saturated primary measure for a new preregistered experiment.
Do not treat the three masks as independent training seeds.


### Old-domain recalibration and swap examples

On 2026-12-25, GPU job 424549 evaluated copies of the six standard seed-0
10k endpoints. All six checkpoint hashes match the independent swap replay.
Maximum absolute discrepancy from the recorded endpoints was below 4e-9.
From old train only, sample 128 pages per color and make 100 fixed IID
batches of 510 draws from 16,384 crops. Start from each endpoint, no
reset. Update only BN running state at momentum .1 without gradients.
The original weights and buffers are intact. Use the original probes and
test images. [Raw rates, hashes and paths](../../experiment_records/ibi_r18_old_bn_20261225.json).

All entries are before → after in percent. Old color is measured on
self-reconstructions. Held joint requires both character and color.

| Source and mask | Old color | Held swap joint | Held self joint |
|---|---:|---:|---:|
| Factorized checker | 60.62 → 75.27 | 63.98 → 31.47 | 100.00 → 64.24 |
| Factorized reverse | 78.00 → 75.81 | 62.60 → 34.39 | 100.00 → 64.40 |
| Factorized balanced | 65.60 → 76.00 | 68.00 → 38.54 | 100.00 → 67.40 |
| **Factorized mean** | **68.07 → 75.69** | **64.86 → 34.80** | **100.00 → 65.34** |
| Entangled checker | 97.05 → 83.45 | 26.67 → 18.59 | 99.84 → 62.49 |
| Entangled reverse | 97.00 → 81.37 | 27.78 → 23.61 | 99.99 → 63.60 |
| Entangled balanced | 99.56 → 79.49 | 31.95 → 26.75 | 100.00 → 62.95 |
| **Entangled mean** | **97.87 → 81.44** | **28.80 → 22.98** | **99.94 → 63.02** |

Old-domain probes and reconstructed characters stay at 100%. The old
color baseline was 100% for both sources. Factorized recovers 7.62 points
on average but loses ground on reverse. Entangled loses 16.43 points.
Old MSE moves from .04206 to .03523 and from .01567 to .03268 respectively.
Both lose held self and swap quality. Old-data calibration alone fails to
restore both domains here. The test cannot identify irreversible forgetting.

Job 424550 recomputed five swap metrics for all 12 original endpoints,
exactly matching stored values before RGB conversion. Each mask covers
16,384 held swaps. [Gallery](https://ibi-research-lab.duskyhotel4.chatgpt.site/#examples)
shows one case per target color sampled without seeing predictions plus
one per F/E joint-correctness category per mask. Images use the same
visible donors across models. The real held target is for reference only.
See logs/IBI-R18-SWAPS-424550/manifest.json under the VVI clone.

### Paired replication and BN interventions

[Setting and decision rule](../../../variance-versus-invariance/experiment_log/SETTINGS.md#ibi-r18-next-s1--paired-replication-and-bn-interventions)
and [42 job receipts](../../experiment_records/ibi_r18_next_20261225.json).
GPU preflight 424556 covered source pairing, four FT modes, calibration
and frozen-layer checks. All 42 jobs were submitted under fc6dd77.

- Replicate the pilot's +8.17 point matched swap gain difference with
  paired seeds 1–3. Six new source jobs keep 38 ages each. Eighteen
  afterok transfers start at epoch 100, with FT draw seed 0. Recalibrate
  both source and endpoint on the same final 256 visible batches. Report
  per-pair mask means, range and balanced-mask mean separately from seed 0.
- Seed 0 crosses two arms and three masks with three new controls. In
  all 23 BN layers fix source running statistics during training, freeze
  gamma/beta, or do both. Compare to existing standard FT. Running in
  eval mode changes the normalization in the forward pass and gradients.
  Audit frozen state, validation fit, source retention and transfer.
  Repeat old calibration on copies of every new endpoint.
- Keep all checkpoints on HOLD through paired review. Never use these
  test results to select weights or transfer length.

### December 26 interim results

The [review file](../../experiment_records/ibi_r18_next_review_20261226.json)
records all 42 jobs, the [original launches](../../experiment_records/ibi_r18_next_20261225.json)
and the matched controls. Ten jobs finished with wrapper exit 0. Two seed-2
sources are training, 18 await slots and 12 await successful source jobs.
Accounting was unavailable. Receipt IDs, queue, stdout, empty stderr,
completion markers, metrics and indexed file sizes agree. SHA-256 values
for the 94 retained checkpoint files come from their indices. No model
files were rewritten or rehashed. All remain on HOLD.

**Source representation.** At epoch 100, seed 1 produced 99.56% vs 25.61%
joint swap on source validation (Factorized vs Entangled), compared with
93.07% vs 44.19% for seed 0. Both new models score 100% on self generation
and swap character accuracy. Validation pixel MSE is .001824 vs .001857.
The pair shares initialization and all 100 epoch orders. Both have 110
validation points and all 38 fixed snapshots. The contrast in source color
control replicated. No independent OOD replication has finished.

**Adaptation with frozen BN.** Each row compares the same two seed-0
sources on the same mask. Use the original step 0 and step 10,000 with
each job's own running state. Gain difference is (F10k − F0) − (E10k − E0),
in percentage points. Do not pool it with the pilot's separate +8.17
matched terminal recalibration contrast. Checker starts at 35.89% vs
11.96%. Reverse starts at 33.86% vs 13.32%. Standard reuses prior jobs.

| Mask | Frozen during FT | Jobs F / E | Swap joint F / E (%) | Gain difference | Old color F / E (%) |
|---|---|---|---|---:|---|
| Checker | None | 423591 / 423592 | 63.98 / 26.67 | +13.37 | 60.62 / 97.05 |
| Checker | Affine | 424562 / 424563 | 63.76 / 26.42 | +13.40 | 61.30 / 96.90 |
| Checker | Statistics | 424558 / 424559 | 70.50 / 28.32 | +18.24 | 63.48 / 84.01 |
| Checker | Both | 424564 / 424565 | 70.62 / 28.73 | +17.96 | 60.99 / 83.79 |
| Reverse | None | 423595 / 423596 | 62.60 / 27.78 | +14.29 | 78.00 / 97.00 |
| Reverse | Statistics | 424566 / 424567 | 70.42 / 29.50 | +20.37 | 67.21 / 99.15 |

All eight transfers passed the 23-layer audit and 46-point curve checks.
Draw and data manifests matched the corresponding standard condition.
Visible validation MSE ranges from .001841 to .001853 across the twelve
entries above. With both frozen, checker swap characters are 99.98% vs
99.59%, swap colors 70.64% vs 28.92%, and both frozen probes are at 100%.
The additional joint gain therefore persists without adapting BN running
state or affine parameters. Holding statistics fixed also changes training
normalization and gradients. The comparison cannot remove BN itself, or
the prior learned structure, from the explanation.

**Recovery.** Recalibrating copies on old data after both were frozen
during FT changes old colors from 60.99% to 91.28% for F and 83.79% to
88.06% for E. Held swaps fall to 46.33% and 25.59% respectively. Recovery
depends on training conditions and incurs a new-domain cost. Complete the
reverse and balanced cells before generalizing. The planned paired-seed
test awaits the standard transfers from seeds 1–3.

### December 27 final results

**All 42 jobs finished.** Six sources reached 250,000 steps and 36
transfers reached 10,000 steps. [Verified results and per-job paths](../../experiment_records/ibi_r18_next_results_20261227.json).
The last exit was 07:07:22 Dubai. With sacct unavailable, verification
used all receipts, exit codes, empty stderr, completion records, training
counts and evaluation histories. The three source pairs shared initial
weights and all 100 epoch permutations within each pair. The 36 transfer
jobs matched their pilot masks, images and sampling sequence. All 23 BN
layers per job passed their audits. Compute job 436279 verified the hashes
of all 306 indexed model files. All stay on HOLD, including 228 fixed
source snapshots. No cleanup or additional training.

**Registered replication.** Use the same final 256 visible batches for
both source and endpoint, each initialized with source running buffers.
Numbers are percentage points of held swap joint improvement. Average
masks within each pair, then weight the three new pairs equally.

| Pair | F gain | E gain | F−E checker | Reverse | Balanced | F−E mean | Raw F−E mean |
|---|---:|---:|---:|---:|---:|---:|---:|
| Pilot 0 | 20.83 | 12.66 | 8.49 | 8.11 | 7.92 | 8.17 | 16.27 |
| 1 | 41.93 | 2.96 | 37.21 | 37.96 | 41.73 | 38.97 | 22.34 |
| 2 | 35.25 | 30.40 | 1.45 | 3.37 | 9.72 | 4.85 | −11.74 |
| 3 | 34.34 | 32.54 | 1.74 | 3.97 | −0.28 | 1.81 | 3.28 |
| New only | 37.17 | 21.97 | 13.47 | 15.10 | 17.06 | 15.21 | 4.63 |

Every new pair mean is positive and the balanced mean is positive, meeting
the registered directional rule. Magnitudes span 1.81–38.97 points.
Removing pair 1 in a sensitivity check gives +3.33 points. These are
three independent pairs. The single reverse direction on seed 3 balanced
and the raw reversal on seed 2 matter. For seed 2 the native trajectories
are F 34.45→59.72% and E 17.06→54.08%. Matched calibration yields F
24.91→60.16% and E 23.96→54.36%. The sign changes largely at the start.

On average matched swaps were F 31.10→68.27% and E 19.82→41.79%.
The gain contrast is +14.87 points for color and +0.17 for character.
Both fixed probes reached 100% and matched held self generation reached
99.98% in both arms. Final native visible MSE averaged .001826 vs .001851.
Source validation swap scores were F 99.56, 93.46, 99.17% and E 25.61,
77.05, 88.38% in seed order. E varies substantially despite fixed labels.
The experiment supports a conditional adaptation difference in color
composition. Its size and mechanism remain open.

**Seed 0 BN interventions.** The table uses raw endpoints and raw gain
contrasts averaged over all three masks. The last two columns give results
on copies recalibrated with 100 old train batches. Each pair is F / E.

| Frozen | Held swap % | Raw gain difference (pp) | Old color % | Old color after % | Held swap after % |
|---|---:|---:|---:|---:|---:|
| None | 64.86 / 28.80 | 16.27 | 68.07 / 97.87 | 75.69 / 81.44 | 34.80 / 22.98 |
| Affine | 64.70 / 28.54 | 16.37 | 68.50 / 97.84 | 76.20 / 81.93 | 35.24 / 22.90 |
| Statistics | 71.72 / 28.01 | 23.92 | 62.87 / 88.88 | 91.87 / 92.24 | 50.12 / 27.36 |
| Both | 71.77 / 29.36 | 22.62 | 62.92 / 92.02 | 91.81 / 89.87 | 51.42 / 25.93 |

The extra gain persists with both frozen in all masks (+17.96, +19.67,
+30.23). This excludes a requirement for BN updates in this pilot. The
normalization itself and the forward/gradient effects of eval mode remain.
On the three new standard pairs, old recalibration changes old color
64.82→74.87% vs 77.83→82.09% and held swaps 67.98→29.59% vs 41.64→22.56%.
Individual outcomes vary. Old-domain recovery is partial and has costs.

### Bidirectional OOD time course

**IBI-R18-AGE-S1 · 2026-12-29 launch.** Submitted 45 bundles,
447977–448021. See the [latest early review](#january-1-early-review) for the completed original grid and denser sampling.
[All receipts, child directories and source SHA-256 pins](../../experiment_records/ibi_r18_age_20261229.json)
· [Protocol and decision rule](../../../variance-versus-invariance/experiment_log/SETTINGS.md#ibi-r18-age-s1--bidirectional-time-course)
· [Project view](https://ibi-research-lab.duskyhotel4.chatgpt.site/#ages).

At source epochs 0, 0.1, 0.5, 1, 5, 20, 50 and 100, compare F and E
from seeds 1–3 on each of three half-coverage masks. The source F
validation swap joint mean at 0.5 is 99.61%. The question is whether
a later snapshot with similar source skill behaves differently in
unsupervised adaptation. Static source scores alone cannot date IBI.

| Shift | Inputs | Training cells | Held test | Frozen probe |
|---|---|---:|---:|---|
| COLOR | 16 familiar glyphs × 8 novel colors | 64 × 256 | 16,384 | 16-way character |
| CHAR | 6 novel uppercase A–F × 8 familiar colors | 24 × 256 | 6,144 | 8-way color |

Each job independently restarts each child transfer from a pinned source.
The complete design has 288 slots. Initial F and E weights match exactly,
so the 18 random baselines each count once. Reuse the 18 completed
epoch-100 COLOR transfers. The original plan added 252 transfers, 135 CHAR and 117
COLOR. All 48 source snapshot hashes, initializations and paired
permutation histories passed GPU preflight. Source heads are removed.
No replay, no labels in FT, no extra codes. Use 510 images per update
for 10,000 updates. The two support sizes imply different exposure per
image. Compare ages and arms within each direction.

Follow fixed readouts before, throughout and after FT on full features
and both halves. Score swaps separately from direct reconstructions.
Contrast same-batch BN-calibrated endpoint gains, retain raw trajectories,
old retention and random controls. For each metric separately, look for
two adjacent nonzero source ages with positive F minus E differences
for each seed after averaging masks, positive balanced mean and positive
mean F gain. Report continuous trajectories, failures and censoring.
A difference in gain does not isolate a learning mechanism. The known
100-epoch COLOR endpoint is reused evidence. Do not count masks or
shared baselines as independent replication.

In VVI the launcher is `scripts/submit_r18_age.sh`. Each receipt lives in
`slurm_logs/IBI-R18-AGE-S1`. Use the recorded paths under `logs/`
to audit children individually. For local copies or a Slurm compute node,
`python scripts/review_r18_age.py --root logs --output /tmp/age-review.json`
checks trace integrity and reports matched gains only for complete pairs.
All checkpoints remain on HOLD until review.

**First pair, December 29 at 16:45 Dubai.** Both children reached step
3,950. The shared 3,000-step cut below uses native BN only. The fixed
source color probe declines even as swap joint improves. This is one
mask and one seed, with no terminal BN matching. The trajectories are
included under `pilot_progress` in the launch record above.

| Job | Arm | Held color probe, 0 to 3k | Swap joint, 0 to 3k | Visible MSE at 3k |
|---|---|---:|---:|---:|
| 447977 | F | 100.00% → 79.96% | 11.23% → 70.77% | 0.003183 |
| 447978 | E | 98.36% → 63.40% | 12.63% → 27.56% | 0.003212 |

#### December 30 interim results

At 21:10:09 Dubai, 28 bundles had finished, 2 were running and 15 were
pending. The [audit](../../experiment_records/ibi_r18_age_review_20261230.json)
accepted 154 new transfers and 18 reused COLOR results. Epoch 20 has
10 of 36 transfers complete. Epochs 1 and 50 are pending. No comparison
below bridges a missing age.

**Both shifts show a swap advantage by 0.1 epoch (250 source updates).**
The first two positive ages, 0.1 and 0.5, both pass the registered rule.
The onset is left-censored. These data cannot distinguish an earlier
onset or establish a lag behind source composition. The table gives
F minus E in percentage points of improvement from step 0 to 10,000
after matching BN calibration. Each seed contributes one three-mask mean.

| Source epoch | COLOR swap joint | COLOR character probe | CHAR swap joint | CHAR color probe |
|---|---:|---:|---:|---:|
| 0.1 | +31.34 | −1.27 | +32.33 | +34.48 |
| 0.5 | +21.31 | +0.08 | +42.15 | +1.09 |
| 5 | +24.90 | +0.29 | +48.47 | +13.23 |
| 100 | +15.21 | +1.19 | +15.46 | +6.31 |

At epoch 5, held self joint accuracy reached 99.96/98.20% for COLOR
and 99.99/99.58% for CHAR (F/E). Swaps reached 74.67/15.42% and
70.07/18.59%, respectively. Random initialization reached 7.78% and
7.50% on swaps. The advantage can weaken later. At epoch 100 the CHAR
swap contrast reversed in seed 3 (−9.86 points).

At 0.1 epoch, matched final visible MSE is close (F/E 0.002174/0.002185
on COLOR, 0.002495/0.002507 on CHAR), though held self scores differ.
All nine mask-by-seed gain contrasts favor F at both early ages and
epoch 5 in each direction. These are three source pairs. With native BN
the swap contrast at epochs 0.1 and 0.5 is +28.92/+26.36 points on COLOR
and +31.70/+42.85 on CHAR. Some native curves decline after early gains.
For COLOR at epoch 0.1, F averages 77.42% at 100 FT steps and 57.40% at
10,000. Keep the fixed endpoint and report that decline separately.

**Neither fixed probe establishes recognition onset.** COLOR character
readouts approach ceiling in both arms. At epoch 0.1 the CHAR color
probe fell from 100% to 81.54% in F and from 90.68% to 37.74% in E.
The large positive contrast reflects less loss. F had negative mean
color-probe gains at every complete positive age. These results support
an early difference in composition under adaptation. Reuse of an existing
factorization and changes in representation alignment remain possible.

#### December 31 original grid audit

[Audit and paired contrasts](../../experiment_records/ibi_r18_age_review_20261231.json)
at 11:26 Dubai matched 45 receipts and found 40 clean exits.
222/252 transfers passed the full 10,000-step audit, including 46 evaluation
points and both BN recalibrations. For 444 downstream files, index byte
counts matched disk sizes. Model hashes were not recomputed in this log
audit. With 18 earlier COLOR runs, 240 of 270 design cells are available.

Jobs 448017–448021 all failed with CUDA OOM on ws-l3-013 during their
first CHAR balanced transfer after the baseline. Five baselines and
25 unstarted transfers are excluded. Only F seed 1 at epoch 50 finished
all six transfers. Leave this age blank until every pair is present.

Newly complete ages, F minus E difference in gains, in percentage points.
Both endpoints use the same final 256 batches for BN calibration.

| Source epoch | COLOR swap | COLOR character | CHAR swap | CHAR color |
|---:|---:|---:|---:|---:|
| 1 | +16.18 | +0.34 | +48.03 | +13.40 |
| 20 | +23.16 | −1.46 | +17.99 | +18.41 |

Both swap comparisons pass at all five sampled ages from 0.1 through
20 epochs. The advantage is nonmonotonic. The first observed positive
age was 250 updates on this grid. The actual onset could be earlier.
Neither recognition metric passes at two adjacent ages. At epoch 20
the matched CHAR color probe starts at 100% in F and ends at 97.69%.
E drops from 99.82% to 79.11%. The positive contrast measures less
forgetting. Both COLOR character endpoints exceed 99.8%.

#### December 31 early transfers

[Registered protocol](../../../variance-versus-invariance/experiment_log/SETTINGS.md#ibi-r18-early-s1--early-source-snapshots)
· [Job IDs, paths, launch status and hashes](../../experiment_records/ibi_r18_early_20261231.json)
· [Interactive view](https://ibi-research-lab.duskyhotel4.chatgpt.site/#ages).

IBI-R18-EARLY-S1 adds 180 transfers, 90 per direction. Each source age
crosses F/E, three paired source seeds, two directions and three masks.
The following scores are validation percentages **before OOD adaptation**.
Joint label accuracy requires both targets to be correct. The second target
is color for F and (character + color) mod 8 for E. A successful label
prediction alone need not yield a usable swap.

| Source step | Epoch | Training images | Own label accuracy F / E | Source swap F / E |
|---:|---:|---:|---:|---:|
| 1 | 0.0004 | 512 | 1.01 / 0.93 | 0.78 / 0.78 |
| 10 | 0.004 | 5,120 | 19.91 / 4.95 | 0.78 / 0.76 |
| 25 | 0.01 | 12,800 | 66.03 / 87.58 | 1.16 / 1.04 |
| 50 | 0.02 | 25,600 | 100.00 / 100.00 | 17.63 / 11.34 |
| 100 | 0.04 | 51,200 | 100.00 / 100.00 | 50.50 / 12.04 |

Slurm compute check 451390 verified 36 source hashes and all pairings,
including the six epoch-50 sources, and both probe directions. Submit
using VVI `scripts/submit_r18_early.sh`, pinned revision `e3ba943`.
451394–451395 and 451401–451428 cover the early grid. Replacements
451396–451400 correspond in order to 448017–448021, use the same
AGE-S1 protocol and distinct RETRY directories, and preserve every
original file. The launch excluded ws-l3-013. Receipts are in
`slurm_logs/IBI-R18-EARLY-S1/` and outputs in
`logs/20261231__IBI-R18-{EARLY,RETRY}-*/` under the VVI clone.

The analysis is exploratory because the original time course motivated
these five earlier points. Apply the same paired screen to each outcome
on the expanded 13-age grid. Missing ages interrupt adjacency. If steps
1 and 10 pass, report an upper bound of one update. No unique onset can
be inferred from a disconnected positive point or a ceiling-limited probe.
Keep the original results available separately. Run
`python scripts/review_r18_age.py --include-early --root logs --output /tmp/early-review.json`
in VVI locally or on a Slurm worker. The 450 unique cells include
the shared random baselines and 18 reused endpoints once. Every
checkpoint remains on HOLD.

#### January 1 early review

At 2027-01-01 06:09:20 Dubai, jobs 451394–451405 had exited successfully.
451406 and 451407 were running and 451408–451428 queued.
[Combined audit and matched pairs](../../experiment_records/ibi_r18_early_review_20270101.json)
· [Job paths](../../experiment_records/ibi_r18_early_20261231.json)
· [Progress](../ACTIVE_RUNS.md)
· [Interactive curves](https://ibi-research-lab.duskyhotel4.chatgpt.site/#ages).

Each of the 77 accepted children in this batch completed 10,000 updates
and 46 evaluations. All 154 downstream checkpoint sizes matched their
HOLD records. The 30 replacements restore the original 270 design
cells. Including 47 early transfers, the expanded grid has 317/450 valid
cells. No invalid completed runs. Matches use the same final 256
visible batches to calibrate both endpoints. Numbers below are F minus E
differences in gain, in percentage points. The probe reads the familiar
factor. The swap must recover both factors. Each complete row averages
three masks within each of three source seed pairs.

| Pretraining updates | COLOR swap | COLOR character probe | CHAR swap | CHAR color probe |
|---:|---:|---:|---:|---:|
| 1 | −0.18 | −2.65 | +0.76 | −0.55 |
| 10 | incomplete | incomplete | incomplete | incomplete |
| 25 / 50 / 100 | pending | pending | pending | pending |
| 250 | +31.34 | −1.27 | +32.33 | +34.48 |
| 1,250 | +21.31 | +0.08 | +42.15 | +1.09 |
| 125,000 (epoch 50) | +16.34 | −0.62 | +7.50 | +7.14 |

**Timing.** For both shifts the earliest observed adjacent passing swap
pair is 250 and 1,250 source updates. The evidence places a sustained
difference by 250 updates. The earlier gap prevents dating its onset.
COLOR fails at step 1 with seed contrasts +0.45, −0.60 and −0.40.
CHAR passes only the single-point screen at step 1 with +1.07,
+0.49 and +0.74. Balanced gives +1.59, checker +1.53 and reverse
−0.82. Terminal CHAR swap accuracy is 7.96% F, 7.17% E and 7.50%
from the matched random start. The F gain exceeds random by only
0.47 points on average and in 5/9 mask by seed comparisons. At step
250 both shifts exceed their random gains in all nine comparisons.
Treat those as paired observations from three seeds.

**Partial evidence at step 10.** Of 11 completed early transfers at this
age, the following comparisons pair F and E on the same seed and mask.
Only seed 1 has matched pairs. Do not aggregate these as a complete age.

| Shift | Seed 1 balanced swap | Seed 1 checker swap |
|---|---:|---:|
| COLOR | +7.49 | +5.98 |
| CHAR | −0.16 | +4.04 |

**Recognition.** Neither fixed probe has consecutive qualifying ages.
At step 1 even the F starting probe is sensitive to BN recalibration.
It reads 81.07% before and 6.67% after calibration on COLOR and 82.51%
before and 19.66% after on CHAR. The readout stays frozen. A loss of
transfer accuracy cannot establish that information has disappeared
from the representation. At step 250 the CHAR color probe loses
18.46 points for F versus 52.94 for E. The positive difference measures
relative retention.

**Later ages.** The completed epoch-50 replacements extend the COLOR
swap streak through epoch 100. CHAR passes at all sampled ages from
epoch 0.1 through 20. At epoch 50 the three CHAR seed contrasts are
+28.74, +5.06 and −11.31. Seed 3 reverses again at epoch 100 (−9.86).
A positive average does not imply a stable advantage.

Next, wait for all three source pairs at 10, 25, 50 and 100 updates.
Re-evaluate the registered adjacency rule, including 1/10 and 100/250.
Do not infer a specific first step across any missing measurements.

### Next experiments in order

| Priority | Proposed comparison | Primary question and decision |
|---|---|---|
| Active | Bidirectional F/E transfers at 13 ages | Remove all heads, fresh optimizer, no replay. Track step 0, learning curves, held-out gains, swaps and old retention. Fixed probes are primary, refits diagnostic. Check full, complementary masks and matched-size controls. |
| P0 | Gradually reconnect the two checkerboard blocks | Hold 64 training cells, sample count and marginal frequencies fixed. Exchange cells in 2×2 blocks. Use 0, 2, 8, 16, 32 cross-block cells with 32 common test cells and common visible donors. Rotate splits and control color difficulty. |
| P0 | MPI3D-Real and shared latent | Validate the [physical data](../../../variance-versus-invariance/manuals/mpi3d_real.md) first. Balance size, position, viewpoint and background, reserve unseen colors and combinations. Repeat with both heads reading one representation. Use fixed probes when swaps lack a defined subspace. |
| P1 | Characterize timing across independent trajectories | Three new pairs finished. Target five for primary reporting. Treat downstream seeds as nested repeats. Compare trajectories using source and initial OOD fit, never select by final test. |
| P1 | Freeze or reinitialize encoder and decoder | Review BN controls first. Remeasure step 0 after intervention. Quantify decoder dependence and feature updates independently. |
| P1 | SmallNORB and ViT; V3 and RD under the new protocol | Change one factor at a time. Test a different visual transformation and backbone, then compare grouped, supervised and distilled sources. |
| P2 | UT-Zappos and NSynth; Ada-GVAE | Test real attribute combinations and new instruments with balanced support. Check pair-based learning without pair aggregation. |
| Deferred | New content, free codes and further V3 sweeps | Keep KMeans, replay, remapping and extra capacity separate from old-content IBI. |

### Prior question and scope

After explicit training constraints establish disentangled representations, can
those representations remain useful and factorized during reconstruction-driven
fine-tuning without the original constraints or organized data?

Persistence describes an empirical property, not a proven mechanism of bias
internalization. Reconstruction quality or current-map recognition alone is NOT
evidence of disentanglement. Architecture, initialization, VQ commitment and
normalization remain inductive biases even when the four V3 losses are removed.
"V3 loss" means content + style + sample + fragment; "V3 entire loss" additionally
includes reconstruction and weighted commitment.

IBI is the hypothesis that explicit pretraining constraints become transferable
learning preferences encoded in the learned system. IBP remains a descriptive
outcome, not a synonym for a demonstrated internalization mechanism. Removing
V3 loss does not remove architecture, commitment, pretrained initialization or
all data organization. In particular, the current source RD-V3 comparison
retains same-style pages and mean-style decoding to match the teacher.

## Existing evidence and limitations

- [RQ4](RQ4_AGUSA.md) shows strong visual new-style fine-tuning without V3 loss,
  including mixed-style triplets and very small data. BN/optimization changes
  matter; this is not an isolated arithmetic effect.
- [RQ5](RQ5_NEW_CONTENT.md) supports K32 mixed old/new-content fine-tuning,
  including new colors. These experiments still use organized data and unlabeled
  feature-cluster initialization. High purity can coexist with style-specific
  aliases and remapped old codes. Do not claim random code initialization or
  that new-content learning has already been shown without organization.
- V3 paper section 4.3 already reports reconstruction-only EC2-VAE fine-tuning
  on unseen styles. Therefore reconstruction transfer itself is not claimed new.
  IBP focuses on constraint removal, persistent factorization and causal controls.

## Registered hypotheses

| ID | Hypothesis | Current status | Decisive control |
|---|---|---|---|
| IBP-H1 | V3's visual persistence extends to pitch/timbre audio | STFT target reconstruction improves and source pitch persists; target pitch and source timbre control fall short | same healthy pretrained model, keep/remove V3 loss on new instruments |
| IBP-H2 | Organized data cease to be necessary after successful acquisition | Mixed and organized share notes per update. Hex IID holds out combinations and removes page grouping | compare grouping in an objective that uses it |
| IBP-H3 | Persistence can follow supervised factor learning, not only V3 | E seed 0 held-out reaches 100% fixed and 96.78% swap joint, old color control degrades | matched architecture/data/budget and source behavior; remove all label losses in FT |
| IBP-H4 | Observed transfer requires useful pretrained factorization, not just an easy target task | B weak at source and after FT, used as a negative control. Strong comparisons now take priority | reconstruction-pretrained and random-init controls |
| IBP-H5 | Persistence occurs in another architecture/objective | deferred | beta-TCVAE then Ada-GVAE; do not change modality and architecture together |
| IBI-H6 | Source factorization and later IBI can transfer through representation distillation without the student's own V3-loss training | Five RD ages measured on one trajectory. Earlier study kept source page-mean decoding | same teacher, source leakage covariates, matched recon-only FT |

## RD-V3 source-age transfer, 2026-11-21

Source evidence: [VVI acceptance](../../../variance-versus-invariance/experiment_log/analyses/20261121_RD_HEX_ACCEPTANCE_AND_SOURCE_AGE.md).
Both source students finish200epochs with best/final full-VAL1:1/purity1.0,
16active codes,ppl16. Choose LR1e-4 by lower loss-selected reconstruction
(.017543 vs .019644), without OOD selection. Continuous-content style leakage
is NOT fully matched (+.104 whitened probe accuracy versus teacher at best),
although discrete VQ style readout stays chance. This is exploratory transfer,
not yet a mechanism-isolating experiment.

Early checkpoints were rotated out. User authorized a fresh same-seed LR1e-4
replica of50epochs, not200, with four prespecified ages. Same seed is NOT an
independent replication, nor a recovery of the deleted weights.

| Completed epochs | File epoch | Updates | Purpose |
|---:|---:|---:|---|
|1|0|2500|Earliest epoch-end state; nearly saturated mapping in old trajectory|
|5|4|12500|Early embedding/reconstruction refinement|
|20|19|50000|Intermediate, including non-monotonic recon behavior|
|50|49|Later fitting without repeating500k updates|

Source teacher/data/objective/optimizer/monitoring stay unchanged. Permanent
atomic snapshots survive current/best rotation. Do not replace a fixed age
after viewing OOD outcomes. Mapping saturation is not complete convergence.

### Matched target protocols

All12 FT jobs use10k steps, no arithmetic, no distillation/rank/four-term V3
loss. Encoder/style head/decoder/BN remain trainable. Only source paths,
run name and expansion path change from these exact templates:

| Task | Historical no-V3-loss template | Data / images per update | VQ | Optimized loss |
|---|---|---|---|---|
|New style|[Random triplets](../../configs/hex_rank2_v3only_ood_randomtriplet_structure0_10k.yaml)|16contents x8OODcolors x256images/cell;170mixed-color triplets=510images;no replay|K16 frozen|recon + .1commit|
|New content|[K32 replay1](../../configs/hex_rank2_newcontent_k32_mixed_replay1_v3loss0_s0_10k.yaml)|A-F256images/cell + old16 original10000images/cell;8oldcolors;384new+384old images in one forward|K16->32,image EMA|Lnew+Lold, each recon+.1commit|
|New content+style|[All-content OOD](../../configs/hex_rank2_allcontent_ood_k32_mixed_replay1_v3loss0_s0_10k.yaml)|22contents x8OODcolors x256images/cell;384+384 in one forward|K16->32,image EMA|same as new-content|

All AdamW1e-4,WD.01. New K32 atoms use unlabeled new-TRAIN feature KMeans,
not random vectors. Every age/domain gets its own expansion; never reuse the
teacher's or another age's atoms. Keep original16 vectors initially, then all32
receive image EMA. Old in the third task means old CONTENT in NEW colors.
New-content protocols still use organized data; do not claim otherwise.

References:20261021-1730 randomtriplet;20261101-1634 K32 replay1/V3-loss0;
20261101-2151 allcontent OOD/K32/V3-loss0. Match WITHIN each target task;
the three tasks themselves differ in image budget and old-domain dataset size.

Keep eval250steps, visuals1000 plus baseline/best/final. New-style best uses
the existing validation recon+commitment objective; K32 best uses new-val
recon MSE. Test baseline/best/final only. Recompute current mappings on each
task's original calibration pools. Preserve source health, retention, recon
and loss figures. For K32>22, primary metrics are code purity and majority
recognition, not Hungarian accuracy. Labels never enter the optimization loss.

Ask whether source-distilled representations retain recon-driven transfer,
and whether this changes with source age despite saturated content mapping.
Compare selected AND final FT states with source health covariates; recognition
alone does not demonstrate IBI or explain its mechanism.

### Launch state

Source job312731 waits for GPU audit/preflight312730. Initially both queued
2026-11-21 because the partition is capacity-constrained. The
[campaign manifest](../../configs/ibi/rd_source_age_campaign.json) registers12
configs. A separate dispatcher starts the original source wrapper, then submits
three FT jobs as soon as each atomic snapshot is saved. No source pause/resume
or RNG changes. Queued/submitted is not running.

Live receipt: `runs/campaigns/20261121_rd_source_age/submitted_jobs.json`, with
source job, individual FT IDs, config hashes and failure status. No FT job has
been submitted until it appears there. Preflight checks exact template matching,
three actual RD CUDA10update paths, and re-audits old best/final source states
with unchanged model/BN/VQ/teacher. Failure blocks source launch via afterok.

## E005 retry and E100 transfer, 2026-11-22

All four initial source snapshots were saved. Eleven FT arms completed 10k.
Job312990 failed during GPU model preparation before training. The authorized
retry used the same epoch4 snapshot, data, seed and training recipe in fresh
run and expansion paths. Job314546 completed 10,000 steps, with validation-
selected best equal to final. Held-out A–F/old-glyph recognition is
.41593/.68091 and joint purity is .60929, all in new colors.

[Offline RD-V3 evidence report](../../reports/2026-11-22-rd-v3-source-age-and-ood-transfer/index.html).

The RD-V3 continuation314547 completed 100 epochs (250,000 cumulative
updates) at 18:50 Dubai time. Final source validation is 100% one-to-one and
purity with 16 active codes and reconstruction MSE .02019. All three matched
FT jobs completed 10k from the permanent epoch99 snapshot.

| Task | Job | Best step | Final primary recognition | Final old recognition | Final code purity |
|---|---:|---:|---:|---:|---:|
| New style | 314548 | 9000 | 99.634% | 100.000% | 99.634% |
| New content | 314549 | 10000 | 77.498% | 94.507% | 89.933% |
| New content + style | 314550 | 9750 | 75.358% | 94.904% | 89.651% |

New-style scores use the fixed source mapping. The K32 scores use the current
balanced train mapping. In the joint-shift arm, the old glyphs are measured
in new colors. E100 brings new-content recognition close to E020 on the
original colors. E020 still leads both new-content tasks among the five
source ages. The [job receipt](../../reports/2026-11-22-rd-v3-source-age-and-ood-transfer/data/follow-up-jobs.tsv)
and best/final results are bundled in the offline report.

[Active runs](../ACTIVE_RUNS.md) · [Terminal runs](../ARCHIVE.md) ·
[Source settings](../../../variance-versus-invariance/experiment_log/SETTINGS.md#ibi-rd-hex-s2-r1----continue-through-completed-epoch-100).

## Stage 1: mel V3 audio pretraining (authorized now)

- Reproduce InsNotes pitch/timbre pretraining, with mel spectra requested by the
  author/user, not the original linear-frequency STFT input. No arithmetic.
- Source content is MIDI pitches 60..71; 12 source instruments. Source generation
  follows cyclic 120-note takes, 1s notes, .056s gaps and velocities 80..120.
- A separate immutable InsNotesMelV1 uses 100 takes/instrument, split 80/10/10
  within each instrument before fragments are selected: 960/120/120 takes,
  115200/14400/14400 notes. No OOD recordings enter pretraining.
- Fix broken rendering/envelope code and use fixed log-mel scaling. Archive
  renderer/library versions, soundfont hash, all take hashes and seeds.
- Paper objective bundle: Adam .001, no weight decay, V3 weights 1, commitment
  .01, relativity 15, EMA .95, dead-code threshold 3.2. Batch32 x 12 notes,
  C/S512, K12, fragment style decoding and original BN. Mel128 x 32 frames.
- Initial registered budget 2000 natural epochs = 60000 updates; scheduler
  factor .98 per20epochs. A continuation requires a separate decision.
- Validate all source-val notes deterministically every10epochs, plus final.
  Audio diagnostics every50epochs plus first/final. Only latest/current and
  health-gated macro-best checkpoints are retained, per VVI policy. This differs
  from the paper's minimum-validation-loss selection; report that explicitly.
- Source gate before any FT: validation one-to-one and weighted purity >=.95,
  all12 active, usage perplexity >=10, no numerical failure. Inspect style
  leakage, style->pitch leakage and timbre readout, and accept with a one-time
  full source-test evaluation. Passing purity alone does not establish H1.

### Source acceptance, 2026-11-14

Job280419 completed all2000epochs/60000updates. Complete balanced validation
fails the source gate: final Hungarian.44639, weighted purity.46181; historical
Hungarian peak.71576, no eligible retained macro-best. The read-only GPU audit
separates a BN-statistics reconstruction defect from failed factor learning:
batch-stat inference improves MSE1.76162 -> .33230, but Hungarian remains.44146.
Raw-style instrument readout is near chance; scale-aware pre-VQ pitch readout
remains.92875. Detailed evidence, protocol limits and listening examples are in
[VVI acceptance](../../../variance-versus-invariance/experiment_log/analyses/20261114_INSNOTES_MEL_SOURCE.md).

**Decision:** no audio persistence conclusion and no OOD FT yet. Preserve mel;
prioritize repository-bundle reproduction and a matched same-sample mean-style
pretrain intervention, with separate BN diagnostics. Mean pooling must also be
removed in a later constraint-removal FT arm. These were proposals at S1
acceptance; the matched retry below has since completed. Do not blindly continue the failed endpoint or treat good reconstruction
under diagnostic batch statistics as successful disentanglement.

### Authorized source retry: REPO versus REPO-MEAN

User update2026-11-14 authorizes two matched scratch2000epoch/60k-update runs
under [VVI IBP-AUDIO-S2](../../../variance-versus-invariance/experiment_log/SETTINGS.md#ibp-audio-s2--mel-repo-fragment-versus-mean-style-pretraining).
Both use unchanged mel data, seed0, original BN and repository AdamW/WD.1,
commit.1, EMA.98, threshold16. The only pairwise difference is per-note versus
same-sample mean style input to the decoder; original V3 losses still see raw
style features. Independent best-val-loss retention is now mandatory, including
when all candidates fail the macro-health gate. Fixed original/roundtrip/model
audio examples are exported periodically and for best-val after completion.
Follow the [VVI active ledger](../../../variance-versus-invariance/experiment_log/ACTIVE_RUNS.md)
for job IDs; no OOD fine-tuning or supervised pretraining is part of this launch.

### Source retry acceptance, 2026-11-19

Both REPO runs completed2000epochs/60000updates. Read-only full-validation
audits309087/309091 reload all retained checkpoints, verify unchanged model
state, and compare matched audio. The [VVI acceptance and listening evidence](../../../variance-versus-invariance/experiment_log/analyses/20261119_INSNOTES_REPO_ACCEPTANCE.md)
owns detailed metrics and source provenance; test is still sealed.

- Lowest-validation-loss checkpoints: fragment1880 has1:1=.379792,7active,
  MSE.676734; mean1920 has1:1=.812500,12active,MSE.262874. Final1:1 is
  .440278/.816944. Mean improves useful late representations and reconstruction,
  not the highest-ever1:1 (.859792 fragment vs .819444 mean).
- Mean reduces high-pitch G-B reconstruction MSE67.60% and improves the
  spectral-shape proxy. These are reconstruction improvements, not proof of
  clean timbre/pitch factorization; raw z_s pitch leakage remains substantial.
- The remaining mean error is strongly structured: Pipe Organ and Viola have
  global-map accuracy0 but within-instrument Hungarian1.0, contributing88.89%
  of errors. They separate pitches using style-dependent code permutations.
  A style-conditioned decoder can reconstruct such symbols without a shared
  instrument-invariant pitch identity. Per-style rematching must NOT replace
  the registered global metric, even when code->style probes approach chance.

**Decision:** retain MEAN as the better source recipe, not an accepted IBP
source. Neither reaches the .95 gate. Next diagnose cross-instrument symbol
permutation and controlled content/style swaps before another intervention;
do not automatically extend training or start new-style FT. This acquisition
failure still cannot falsify persistence after successful factor learning.

### Authorized budget continuation, 2026-11-19

Following acceptance, the user explicitly authorizes extending BOTH REPO
sources to the repository's10000epoch budget. This supersedes the earlier
no-automatic-continuation decision, not the source gate. Under
[VVI IBP-AUDIO-S2-R1](../../../variance-versus-invariance/experiment_log/SETTINGS.md#ibp-audio-s2-r1--source-budget-continuation-to10000-epochs),
resume each current1999 for8000 additional epochs, total300000updates, with
unchanged data/objective/BN/optimizer and ongoing LR decay. Independent R1
directories preserve parent runs and inherited bests/history. The registered
question is whether longer acquisition resolves instrument-dependent code
permutations or fragment-code degeneration, NOT whether IBP already works.
No new-style FT or test-set tuning is authorized. Legacy checkpoints do not
contain RNG states; continuation is not claimed bitwise identical to a single
uninterrupted10000epoch run. Follow the VVI active ledger for job IDs.

### 10000-epoch source acceptance, 2026-11-20

Both R1 runs completed9999/300000updates with wrapper exit0. Audit310460
reproduces every retained checkpoint on balanced14400-note validation without
model/BN/VQ changes. [VVI acceptance and listening page](../../../variance-versus-invariance/experiment_log/analyses/20261120_INSNOTES_10000E_ACCEPTANCE.md)
owns the full results. Best-val fragment8600:1:1=.332083,MSE=.230115;
MEAN9000:1:1=.791667,MSE=.185824. Both mapping scores are worse than their
2000epoch loss-best; neither historical1:1 peak improved. Final1:1 is
.387778/.784722. Organ/Viola remain global0/local1 and account for80% of
MEAN's remaining errors. Hinge losses are zero but shared pitch identities are
not recovered. No audio OOD FT and no automatic further continuation.

## RD-V3 image source controls (authorized 2026-11-20)

The user explicitly chose the image HEX teacher rather than audio. Define
Representation-Distilled V3 (RD-V3): same architecture, independent random
encoder/decoder and independently initialized image-EMA codebook, frozen
teacher raw-content/raw-style embedding targets. Do not copy teacher weights.
Teacher: `20261008-1623__VVI-HEX-K16-MEAN-RANK2-S0` macro-best59; fresh
full160000-fragment source-val audit gives1:1/purity=.99998125,16codes,ppl~16,
recon=.04327776. This is a healthy symbol substrate, not proof of perfect
factorization; color and leakage must also be compared.

Objective: own-input reconstruction1 + commitment.1 + content NMSE1 + style
NMSE1. Normalize by fixed per-branch variance from2048source TRAIN pages.
V3 four-term loss and teacher rank penalty are not optimized; original V3
components remain detached diagnostics. Teacher eval/no-grad, student BN and
own VQ train normally. Only source train supplies gradients; val for selection,
test/OOD sealed. Page-mean decoding and organized pages remain matched.

Two seed0 students differ ONLY in LR1e-4 versus3e-4,200source epochs/500k
updates. Same AdamW WD.1, exponential decay,32pages/512images, data order,
initial student state, teacher/checksum, target normalization and diagnostics.
Detailed config/protocol/code ownership:
[VVI RD-V3 reference](../../../variance-versus-invariance/manuals/representation_distillation.md),
[setting](../../../variance-versus-invariance/experiment_log/SETTINGS.md#ibi-rd-hex-s1--representation-distilled-image-v3-source-pair),
[active](../../../variance-versus-invariance/experiment_log/ACTIVE_RUNS.md).

Student readiness: >=.99 global Hungarian/purity,16active,ppl>=15, recon
<=1.25x audited teacher; compare source leakage/per-style behavior (screening
tolerance+.05). Select by validation RD objective, then inspect macro-best
and latest as secondary roles. Keep no more than3checkpoints. A source-only
student success does NOT yet establish IBI. The user will review results
before deciding whether to run matched reconstruction-only OOD fine-tuning.

Interpretation: success in both original and distilled sources would indicate
that directly optimizing V3 loss is not necessary for the student, and that
teacher-derived structure can transfer. Failure is uninterpretable as IBI
failure until source quality and OOD zero-shot starting points are matched.
This is not a clean human-supervised versus unsupervised comparison: targets
carry an unsupervised teacher's information. Recon-only source pretraining is
deferred at the user's request; call it a baseline and a pretraining-constraint
ablation, not a known failure. It remains necessary before broad causal claims.

## Stage 2: new-style fine-tuning

Reserve GM programs [0,4,73,78] (piano, electric piano, flute, Irish flute).
Use new independent recordings and stable global instrument IDs, not conflicting
local file indices. Split complete takes before cropping; report the number of
unique notes per pitch x instrument, not a whole 120-note file as one shot.
Do not use OOD test data to select a source checkpoint or tune a target LR.

First match one accepted source checkpoint across:

| Arm | Target data grouping | FT objective |
|---|---|---|
| Zero-shot | no updates | none |
| V3 retained | 12 pitches, one instrument per sample | recon + commit + V3 loss |
| V3 removed | same organized target notes | recon + commit |
| Organization removed | exactly the same notes, mixed instruments | recon + commit |

Freeze K12 initially, train encoder/decoder and BN, use individual fragment z_s
(not page means). Match images/notes per update, order seeds, optimizer, data
budget, normalization and replay policy. Start with no replay consistently;
old-style retention is an outcome, not assumed. Any later replay/codebook arm is
a separate intervention. Default FT pilot budget is10k updates, three seeds for
confirmation. Specify LR and target sample budget after source acceptance, not
by importing the successful image LR without an audio-scale check.

The retained-constraint arm needs genuinely organized data. Do not apply the
same-style V3 assumption to arbitrary mixed-instrument groups.

### STFT pilot, 2026-11-29

The stock STFT source job321340 ended before its 10k-epoch budget. The
loss-selected file epoch7567 and latest epoch7570 both reach 100% codebook
accuracy and global one-to-one on 1,440 stock source test notes. Use only
`cp_epoch7567.pt` for the matched target pilot, selected by source validation
loss. [VVI source acceptance](../../../variance-versus-invariance/experiment_log/ARCHIVE.md).

The user authorized new-instrument IBI testing with that checkpoint.
Preparation342567 generated four reserved programs with the same STFT and
SoundFont pipeline. GPU preflight342570 checks balanced source validation,
chooses the common FT learning rate on target validation only, and evaluates
zero-shot test results. Formal seed-0 jobs342571/342572/342573 wait on that
preflight and run organized/V3, organized/reconstruction and mixed/reconstruction,
respectively. A mixed batch shuffles the same 384 notes as its paired
organized batch. Each arm freezes K12 and uses 10k updates without replay.
Best-validation and final evaluations include fixed-source and current
mappings, source retention, latent readouts and paired pitch/timbre swaps.
[Registered VVI experiment](../../../variance-versus-invariance/experiment_log/SETTINGS.md#ibi-audio-stft-s1----new-instrument-constraint-removal).

Preflight passed and selected shared AdamW LR .0001. Zero-shot balanced
source and target tests give fixed source-map pitch accuracy .999884 and
.603958, respectively (8,640 and 4,800 notes); log-STFT MSE .299550 and
3.032980. On source swaps, spectral readouts give pitch1.000000 and
instrument.670139, with both real-reference readouts1.000000. The raw style
branch still decodes source pitch at .978819. This is a strong source codebook
with incomplete factor isolation. The zero-shot metrics are baselines for
retention and transfer, not fine-tuning results.

### STFT pilot acceptance, 2026-11-30

All three runs completed 10k updates, with validation-best equal to final.
Target log-STFT MSE falls by about 90% in each arm. Fixed-map source pitch
stays above 98%. Fixed-map new-instrument pitch reaches 87.50% with V3 and
83.33% in both reconstruction arms, below the registered 95% criterion. All
target code errors are on GM program 78 (whistle); piano, electric piano, and
flute each reach 100% in all three arms. Target instrument swap scores are
97.92%, 87.08%, and 89.17%, respectively. Source instrument swap scores
fall from 67.01% zero-shot to 5.44–8.22%.

The seed-0 pilot supports partial transfer and retention of old pitch codes.
The joint IBI criterion remains unmet. Batch reordering under the per-note
reconstruction objective leaves the same target confusion matrix.
[VVI acceptance and failure analysis](../../../variance-versus-invariance/experiment_log/analyses/20261130_INSNOTES_STFT_IBI_ACCEPTANCE.md).

### Matched STFT continuation, 2026-12-01

The user authorized continuing all three arms to 20k cumulative updates
to check the late reconstruction trajectory. Jobs345824/345825/345826
start from their own 10k final model and BN buffers, use the original batch
sequence, frozen K12, and AdamW settings. AdamW moments start fresh because
the parent finals store only model state. Retain the same validation loss
selection and compare both new checkpoints to the fixed 10k test outcomes.
Job345827 assembles 0–20k loss and validation metric plots after the three
training jobs. [VVI continuation protocol](../../../variance-versus-invariance/experiment_log/SETTINGS.md#ibi-audio-stft-s1-r1----extend-the-matched-pilot-to-20k-updates).

All three continuations and the aggregate report completed. Target test
MSE is 5.58–6.42% below each arm's own 10k result. Fixed target pitch ends
at 83.33% across arms. Keep V3 ends at 88.54% source pitch and 11 active
codes after the source drop around 15k. The two reconstruction arms end at
94.98% and 93.84% source pitch. Their validation loss minima are 18.5k
and 19k, versus 20k with V3 retained. The joint IBI criterion remains
unmet across best and final checkpoints.
[20k acceptance and swap comparison](../../../variance-versus-invariance/experiment_log/analyses/20261202_INSNOTES_STFT_IBI_20K_ACCEPTANCE.md).

### Preserved IBI source and stock continuation, 2026-12-02

The original file epoch7567 remains at its existing path and has a read-only
copy at `variance-versus-invariance/logs/insnotes_ibi_source_anchor/cp_epoch7567.pt`
on the cluster. Both match SHA-256
`c2871928db426379f3c651f10bd87d34b173ef999ca51e98c22f0bf5bf7a534f`.
Source job347280 starts separately from the newer epoch7570 and fills the
remaining 2,429 stock pretraining epochs. Keep epoch7567 as the IBI source
anchor when comparing later source checkpoints.
[VVI source continuation protocol](../../../variance-versus-invariance/experiment_log/SETTINGS.md#insnotes-upstream-stft-s1-r1----complete-the-original-10k-epoch-budget).

On 2026-12-03, the source continuation resumed under job349868 from
the last committed file epoch8918 after a GPU memory failure on requeue.
The independent epoch7567 copy still matches the IBI source hash.

Job349868 completed 10,000 epochs (300,000 steps) and evaluated the stock
InsNotes test on 2026-12-04. Validation-loss best is file9893 (.308709) and
final is file9999 (.315060). Both give 100% codebook accuracy and global
Hungarian one-to-one on 1,440 notes with 12 active codes. Their confusion
matrices and mappings exactly match the preserved epoch7567 IBI source in
that test. [VVI run archive](../../../variance-versus-invariance/experiment_log/ARCHIVE.md).

### Matched source checkpoint comparison, 2026-12-06

Repeat the 7,568-epoch source IBI design using the stock validation-loss
best at 9,894 completed epochs. The new preflight353872 reuses the
original LR, fixed mapping and ordered batch hashes. The three matched
10k jobs are 353875/353877/353879; the 20k continuations are
353876/353878/353880 and repeat the 10k optimizer reset. The comparison
uses zero-shot, validation-best and final, with the existing held-out
reconstruction, fixed pitch, source retention and swap metrics.
[VVI matched protocol](../../../variance-versus-invariance/experiment_log/SETTINGS.md#ibi-audio-stft-s2----matched-source-checkpoint-comparison).

Preflight passed. The 7,568 → 9,894 zero-shot source fixed pitch is
99.99% → 100%, and target fixed pitch is 60.40% → 55.52%. Target
swap pitch is 60.83% → 50.83%, with instrument readout 26.88% → 26.25%.
All six fine-tuning stages and comparison jobs 353881/353882 completed by
December 7. The table gives held-out final results with the original fixed
code-to-pitch mapping. Each pair reads 7,568 → 9,894 source epochs.

| Fine-tuning | Target pitch at 10k | Target pitch at 20k | Source pitch at 20k | Target swap pitch / instrument at 20k, 9,894 source |
|---|---:|---:|---:|---:|
| Organized, V3 retained | 87.50 → 56.25% | 83.33 → 39.58% | 88.54 → 40.95% | 60.62% / 100.00% |
| Organized, reconstruction | 83.33 → 64.38% | 83.33 → 64.38% | 94.98 → 73.60% | 58.33% / 99.38% |
| Mixed, reconstruction | 83.33 → 87.50% | 83.33 → 87.50% | 93.84 → 97.00% | 81.25% / 95.83% |

For the 9,894 source, the mixed arm reached 100% fixed pitch on piano,
electric piano and flute, and 50% on whistle at 20k. Its minimum target
validation MSE occurred at 16k. Test MSE rose from .29142 at that checkpoint
to .33027 at 20k with target pitch unchanged. The retained-V3 arm reached
its validation minimum at 20k. Recalibrating its map on target train notes
raised held-out pitch from 39.58% to 77.08%, with 11 active target codes.
The 20k source swap instrument readout was 8.10–9.84% across the three arms,
down from 66.78% before adaptation. Neither source met the joint IBI gate.
This matched comparison covers two checkpoints from one source trajectory
and one fine-tuning seed. Mixed and organized reconstruction see the same
notes in each update, making their divergence insufficient to establish a
general benefit of shuffling. The paired curves and test metrics are in the
VVI run directories ending in `E9894-COMPARISON-10-K` and
`E9894-COMPARISON-20-K`.

### Evaluation contract

- Full held-out pitch x instrument counts are balanced; diagnostics use labels,
  training and reconstruction FT do not.
- Recompute current source code/label mappings at each evaluation if the
  encoder or codebook can move. Report current mapping and fixed initial mapping
  separately, plus assignment agreement; never silently substitute one.
- Measure content accuracy, per-instrument results, weighted/macro code purity,
  active codes, usage perplexity, and both directions of factor leakage using
  recording-disjoint probes. Chance accuracy is1/12 on balanced source factors.
- Test swaps: content from instrument A/pitch C, style from instrument B/pitch E
  should reconstruct instrument B/pitch C. Use synthetic reference audio where
  possible, pitch/timbre readouts, spectrograms and listening examples. Same-input
  reconstruction cannot rule out one branch carrying both factors.
- Report source retention and all trajectories, not only a target-score peak.
  Primary IBP evidence requires preserved factor control/leakage behavior, not
  recognition gains alone. A failed or un-disentangled source cannot falsify IBP.

## Supervised V3-shaped baseline (IBP-H3)

User-proposed and scientifically useful: replace the source factor-discovery
mechanism while keeping the autoencoder/VQ bottleneck comparable. This is an
explicit supervised control, NOT a label-free method result.

Keep encoder, C/S widths, K12, decoder, mel data, BN and reconstruction/commitment
unchanged. Shuffle individual source notes across samples instead of giving
same-style organization. Train pitch predictions from content and instrument
predictions from style, with no four-term V3 loss. A possible objective is:

    L_supervised = L_recon + .01 L_commit
                 + lambda_c CE(content_logits, pitch)
                 + lambda_s CE(style_logits, instrument)

The pitch classifier should supervise the actual discrete-content interface,
not a disconnected bypass; decoder receives predicted codes/style, never labels
or teacher-forced symbols. Both heads are discarded for reconstruction-only FT.
Choose source weights from source validation only, with matched training budget.

Classification is not enough: require similar source content accuracy, timbre
readout, cross-factor leakage and swap behavior before saying the two sources
are behavior-matched. If supervised classification yields entangled features,
report that mismatch; do not interpret failed FT as evidence against supervised
IBP. Additional invariance/adversarial losses would be separately declared.

Interpretation: persistence in both sources suggests a broader consequence of
learned factorization; persistence only in V3 after source-health matching
motivates investigating its geometry/constraints. Neither result alone proves
a mechanism. A reconstruction-pretrained same-architecture control is essential
to distinguish factorization from generic pretraining.

## Deferred work and boundaries

- New content is deliberately deferred until new-style audio results. Decide
  absolute pitch vs pitch class then: another octave is not a new pitch class.
  Capacity, old/new replay and new-atom initialization must be matched.
- beta-TCVAE: remove extra TC regularization first (ordinary VAE KL retained),
  then a separately registered pure-reconstruction arm. Ada-GVAE: remove both
  paired-data assumptions and posterior aggregation. EC2-VAE is a relevant
  published reconstruction-transfer reference, not evidence of novelty.
- Before a strong acquisition/transfer asymmetry claim, compare checkpoints
  before/during/after source disentanglement emergence with the same target FT.

## References

- [V3, ICLR2025, sections4.3 andAppendixA/B](https://arxiv.org/html/2407.03824v3)
- [beta-TCVAE](https://arxiv.org/abs/1802.04942)
- [Ada-GVAE / weakly supervised disentanglement](https://proceedings.mlr.press/v119/locatello20a.html)
- [EC2-VAE](https://arxiv.org/abs/1906.03626)

## Hex P0 pilot

[Submission receipts and baseline](../../experiment_records/ibi_hex_p0_20261220.json)
for adaptation 388195/388196 and sources 388197/388198.

Registered 2026-12-20, seed 0. Does a learned factorization guide subsequent
reconstruction-only learning after page structure disappears, and does it
extend to unseen factor combinations? Separate improvement during learning
from zero-shot performance, source retention and generic autoencoder transfer.
The role of labels is one subquestion.

- Start both V5 arms at the same MEAN-RANK2 K16 source, best macro epoch 59.
  Use configs `ibi_p0_hex_iid_{full,checkerboard}_s0_10k.yaml`. Uniform
  independent draws with replacement, 510 single images × 10,000 steps.
  Train encoder, decoder and BN with reconstruction + 0.1 commitment.
  Freeze VQ, decode individual styles. No replay, page loss, teacher or labels
  in the loss. Report actual pool sizes and preserve the sampling manifest.
- Full uses 16 characters × 8 new colors × 256 crops. Checkerboard uses
  only even (zero-based hexadecimal index + index in sorted style names),
  64 cells × 256 crops. Validate on eligible cells only. Both test on the
  complete disjoint split. Compare the SAME odd cells under both conditions.
  Equal draw budgets mean more repeats per eligible cell for checkerboard.
- Primary readout is the change from step 0 to 10,000 in accuracy under the
  frozen source mapping on odd cells. Report both gains and their difference,
  even-cell gains, old-color retention and reconstruction. Validation-best
  is secondary. If only exposed cells improve, evidence for compositional
  transfer is weak. Inspect per-cell counts. A single seed and one mask cannot
  support a causal claim. Reverse the mask, match unique images and replicate
  on independent sources before generalizing.
- In parallel VVI-IBI-HEX-S1 trains matched reconstruction and ground-truth
  controls (IBP-H4/H3). See the [source design](../../../variance-versus-invariance/experiment_log/SETTINGS.md#vvi-ibi-hex-s1--hexdigits-source-controls-seed-0).
  Use final epoch 59 and review alignment, leakage, swaps and reconstruction
  before repeating identical FT without heads. Report weak sources separately
  with remapped metrics and probes. Random initialization, free-code extension
  and further seeds are outside this first batch.

## Hex P0 results

Reviewed 2026-12-23. [Counts, hashes and best/final scores](../../experiment_records/ibi_hex_p0_20261223_results.json).
Both logs end in a 10,000-step completion message. Each run has 42 evaluation
records, zero VQ drift and an independent test summary. Slurm accounting was
unavailable. Evidence comes from the completed runs, including their logs,
checkpoints and metrics. See the [original receipts](../../experiment_records/ibi_hex_p0_20261220.json)
for the launch snapshot and absolute paths.

| Frozen source mapping | Step 0 | Full 388195 final | Checkerboard 388196 final |
|---|---:|---:|---:|
| Same 64 odd combinations, n = 16,384 | 13,673 | 16,383 | 16,013 |
| Odd accuracy | 83.453% | 99.994% | 97.736% |
| Odd gain, percentage points | — | +16.54 | +14.28 |
| Even accuracy, n = 16,384 | 86.676% | 100% | 100% |
| All new colors, n = 32,768 | 85.065% | 99.997% | 98.868% |
| Old-color test, n = 160,000 | 99.999% | 99.486% | 97.174% |
| Old-color validation MSE | 0.05120 | 0.12208 | 0.14952 |

The initial mapping hash, test filenames, 256-image cell sizes and starting
cell counts match. Only checkerboard excludes the odd cells from both training
and validation. At identical draw budgets its gain trails full by 2.26 points.
All 18 initially imperfect odd cells improved. Of the 46 initially perfect
ones, 45 stayed perfect and cyan × f lost one example. Pink accounts for 330
of 371 residual errors, including pink × 5 (21 to 101 of 256) and pink × 1
(0 to 132). This supports generalization to unobserved combinations within
this single run. Source retention and reconstruction deteriorated. The result
cannot identify a pretraining-specific effect or establish independent style
control.

The validation-selected full checkpoint at step 9,750 ties the final new-color
test and has 99.441% old-color accuracy. For checkerboard the selected and
final checkpoint coincide. Compare held-out test counts, since validation
loss is measured on different sets. Reverse the mask and match unique image
counts before replication.

[Source validation](../../../variance-versus-invariance/experiment_log/analyses/20261223_IBI_HEX_P0_SOURCE.md)
shows 16.06% vs 100% one-to-one for reconstruction B and supervised E. Raw
style vectors predict characters at 100% and 75.71%, respectively. Inspect
swaps, remove both supervised heads and repeat the paired FT at epoch 59.
Keep the weak B source as a separate control with remapped metrics. Compare
E at epoch 30 as a secondary check of late-training instability. This plan predates the
[transfer results](#hex-transfer-results).

## Hex transfer follow-up

Registered 2026-12-23, seed 0. RQ6 / IBP-H3, H4. The two primary checkpoints
are B (388197) and E (388198), each current epoch 59. Load their backbones
strictly, drop the separate heads, initialize a fresh optimizer. Compare to
V3 388195 (full) and 388196 (even training), using the same step-0 majority
protocol on 512 original training pages and matching every test image.
All six arms use the pilot's seed, optimizer, LR, architecture, BN updates,
frozen VQ, 510 independent draws per step and 10,000 steps. No supervised
loss, source replay, grouping, teacher, structure or rank during FT.

- V3 complement trains and selects on the 64 odd cells. Test the 64 even
  cells starting at 14,201/16,384. Compare to those same cells under full
  coverage, and check whether color-specific errors persist under reversal.
- V3 full128 covers all 128 cells using 128 distinct images per cell, matching
  both masks' 16,384-image pool, page order, page draws and exposure budget.
  Compare each parity to the corresponding held-out parity. Validation
  covers all cells for both full-coverage runs. Report selection separately.
- B and E each use full and even training, exactly like 388195/388196.
  For each source, measure step-0 to final change in fixed accuracy on
  identical odd test cells. Compare the gain and remaining gap to full
  coverage, the gain on seen cells and old-color retention. Report available
  headroom and the number of distinct mapped labels. A weak or incomplete
  dictionary bounds B's fixed score. Report Hungarian, purity, raw/whitened
  readout, reconstruction and decoder swaps separately. The late-stage E
  sensitivity check, other source seeds and random initialization are deferred.

Primary evidence for content reuse requires improvement on unseen cells
with the original mapping and a smaller gap to full coverage than explained
by training only exposed cells. Perfect zero-step performance is retention,
not evidence of learning. A new assignment alone cannot prove retention.
Only claim independent style control if swaps work for both factors, relative
to real and self reconstructions. Interpret changing old-color reconstruction
separately. Only B/E isolate added supervision. Single seeds cannot identify
a general causal mechanism.

### Independent source and decoder audit

[Slurm 404275](../../experiment_records/ibi_hex_transfer_source_audit_20261223.json)
compares three sources and the two pilot finals on disjoint 256 fit + 256
score validation pages per palette (4,096 score crops). Additional diagnostic
validation covers both parities, independent of the FT selector. Each target
takes content from a different color and style from another character. Both
donors are from the opposite parity. Score against the 128 RGB cell means.
Real controls reach 100% joint on both palettes. Swaps are diagnostics of
decoder use, with no gradients or selection feedback.

Old-color swapped character / color matches are 0% / 100% for B,
97.80% / 94.09% for E and 100% / 49.12% for V3. B follows the style
donor's character 100% of the time. On odd new-color targets, 388196
achieves 100% character but only 6.49% color matches after swapping, versus
100% / 99.41% for 388195. The corresponding unmodified reconstructions
match color 5.57% vs 99.66%. This limits claims of full factor control.
The images are validation probes, distinct from fixed-code test examples.

Submit with `sbatch` on ws-ia, 1 GPU, 4 CPUs, 32G, 12h using
`bash scripts/run_ibi_hex_transfer_slurm.sh SOURCE SETTING`. This calls
the standard V3 launcher, then evaluates the final checkpoint in a separate
process. See `transfer_probes_final.json` and `transfer_comparison.json` in
each run, alongside baseline, best and final test metrics. The contrast uses
identical test filenames and checks the matched training manifests.

### Launch checks

[Six receipts and early validation](../../experiment_records/ibi_hex_transfer_20261223.json)
at 12:09 Dubai. Initial V3 complement matches the prior per-cell baseline
and shares the same pages with complementary training and validation cells.
E's even training and validation manifests match 388196 exactly. All old
and new test filenames match. On the identical 16,384 odd test cases,
E starts at 15,040 correct (91.797%) versus V3's 13,673 (83.453%).
E can gain at most 8.20 points. Compare residual errors and fraction
of initial errors eliminated in addition to absolute change. The two
500-step validation reports exclude all held-out cells.

## Hex transfer results

2026-12-23, seed 0. Jobs 404300–404305 completed 10,000 updates. All six
saved final evaluations, probes and comparisons. Queue empty at 16:36 Dubai.
Accounting was unavailable. Completion was checked against the logs and
artifacts. All 42 records per run show zero VQ drift. See the
[verified metrics and hashes](../../experiment_records/ibi_hex_transfer_results_20261223.json)
and [run directories](../ARCHIVE.md). We report the registered final step.
Best checkpoints were selected on visible validation cells only.

### Transfer to withheld character and color combinations

Each source keeps its own pre-adaptation majority dictionary. All rows
use 16,384 held-out test images, with 256 per cell. The first three use
the same odd targets. The reverse row tests a different set. Old accuracy
covers all 160,000 old-color images. The last three columns are separate
validation diagnostics on 2,048 targets per parity, using RGB templates
after exchanging the factors from two visible combinations.

| Source and job | Held out | Fixed correct before → final | Change (pp) | Old fixed | Swap character | Swap color | Swap joint |
|---|---|---|---:|---:|---:|---:|---:|
| V3 388196 | odd | 13,673 → 16,013 (83.45% → 97.74%) | +14.28 | 97.17% | 100% | 6.49% | 6.49% |
| Labels E 404301 | odd | 15,040 → 16,384 (91.80% → 100%) | +8.20 | 100% | 99.71% | 96.78% | 96.78% |
| Reconstruction B 404302 | odd | 1,573 → 1,186 (9.60% → 7.24%) | −2.36 | 7.64% | 0% | 100% | 0% |
| V3 404300 | even | 14,201 → 16,006 (86.68% → 97.69%) | +11.02 | 96.76% | 100% | 4.88% | 4.88% |

V3 reduced the number of errors by 86.32% and 82.68% across directions.
Pink accounts for 330/371 and 367/378 residual errors. The swap uses a
visible character donor. Perfect swap character accuracy can coexist with
errors on directly encoded held-out images. Unmodified reconstructions also
rarely match color (5.57% and 4.00%).

E removed all 1,344 initial errors after both heads and labels were
removed. Odd swap joint rose from 26.42% to 96.78%. The old fixed map
remained perfect while old swap color fell from 94.09% to 32.98% and old
validation MSE rose from 0.00977 to 0.16283. B had only 10 of 16 characters
represented in its initial majority dictionary. Refitting the Hungarian
map on the odd test set still gives 17.64% → 16.11% and purity falls
from 19.57% to 16.77%. Every swapped character follows the style donor.

### Full-coverage controls

| Source and job | Unique training images | New fixed | Old fixed | New swap joint (all) |
|---|---:|---:|---:|---:|
| V3 388195 | 32,768 | 99.997% | 99.49% | 99.12% |
| V3 404303 | 16,384 | 99.997% | 98.85% | 98.93% |
| Labels E 404304 | 32,768 | 100% | 100% | 98.97% |
| Reconstruction B 404305 | 32,768 | 6.43% | 6.72% | 0% |

With the same 16,384-image budget as the two V3 masks, 128 images per
cell across all 128 cells recover 99.02% odd and 98.83% even swap color.
Total image count alone cannot explain the color gap.

IBP-H3 has support for old characters in new colors. Per-example source
labels can establish a preference that survives removal of supervision.
Both V3 masks support character reuse, with weak control of held-out
colors. Reconstruction B shows no such content-code evidence. B and E
share initial backbone and input order. Historical V3 differs in source
organization and decoding. One source seed and a weak B dictionary limit
the inference for IBP-H4. Replicate paired source seeds, include a random
start and check E at epoch 30 before ranking training methods.
