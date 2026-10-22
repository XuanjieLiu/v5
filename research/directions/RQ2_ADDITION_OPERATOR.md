# RQ2 - Addition operator and target geometry

## Question

Which label-free operator target produces useful addition dynamics from a fixed
V3 representation: continuous nearest-VQ regression, categorical atom
prediction, or an alias-invariant objective?

## Current Conclusion

- Direct content prediction with nearest-VQ MSE+L1 can learn and overfit, but its
  C512 full-table accuracy remains moderate and held-out-pair transfer is weak.
- Hard target-VQ CE is the strongest tested categorical objective and now
  qualifies a C128 Teacher A for AGUSA.
- Native D4/D8 probes fail despite excellent V3 semantics. Their per-image
  observed-alias target is multimodal, so this is not evidence that D4 is too small.
- Under a matched C128 source, network, data, seed, and 20k budget, hard-VQ-CE
  is substantially easier to learn than 128D nearest-VQ MSE+L1+commit. This is
  a source-teacher learnability result, not an adaptation-utility comparison.

## HEX codeRecon Screen (2026-09-30)

The repaired HEX V2 source supports perfect REPO hard-CE addition and near-perfect
REPO-MEAN addition. This screen asks whether continuous content-code regression
also works on those same frozen C512/K16 representations. Historical uppercase
regression failures do not determine the outcome on the repaired HEX data.

We call the existing Direct VQ-Plus content path **codeRecon**:

```text
x_a, x_b, x_c -> frozen V3 encoder/VQ -> e_a, e_b, e_c
z_pred = plus_net(e_a, e_b)                    # 512D output
q_pred = nearest_source_VQ(z_pred)            # hard forward, identity STE
L = MSE(q_pred, stopgrad(e_c)) + 0.1 * MSE(z_pred, stopgrad(q_pred))
```

There is no image reconstruction objective, CE, L1, or symmetry. Images decoded
for example grids are diagnostics only. Both arms use 2048x3 hidden layers,
LR 1e-4, batch 128, seed 0, and 20k steps; all 136 ordered no-carry pairs are
trained, with 16 fixed eval image triplets per pair. Plus-net is initialized
from scratch and the entire source V3 remains frozen. The 512D output head is
necessarily larger than hard-CE's 16D head; hidden-layer sizes are matched.

- REPO: epoch-199 source, matched to `20260924-1231__hex_k16_repo_hardce_h2048x3_s0_20k`.
- REPO-MEAN: epoch-49 source, matched to `20260924-1231__hex_k16_repo_mean_hardce_h2048x3_s0_20k`.

Checkpoint selection minimizes the weighted MSE/commitment objective. Compare
loss-selected best and latest number/exact-code accuracy, LMCA and MLCCR16 with
the corresponding hard-CE run; do not compare CE and MSE loss magnitudes. The
teacher gate remains number >= .60 and exact-code >= .50. Report distance from
the matched hard-CE accuracy as well, because these HEX references are near 1.0.
This frozen-V3 phase tests operator learnability and cannot improve V3 purity.

Config files: `configs/hex_k16_repo_codeRecon_h2048x3_20k.yaml` and
`configs/hex_k16_repo_mean_codeRecon_h2048x3_20k.yaml`. Jobs/run names are recorded
in [ACTIVE_RUNS](../ACTIVE_RUNS.md) after the CUDA smoke passes.

## HEX Acceptance And Continuation (2026-10-02)

REPO codeRecon completed 20k: loss-selected best at step 19500 reaches
number/exact-code/LMCA `1.0` on 136 ordered pairs (2176 image triplets).
REPO-MEAN selected/latest step 20000 reaches `.588235` (80/136), despite its
lowest evaluation loss `.459494` (MSE `.452402` + `.1 * .070915` commitment).
Its step-19500 accuracy was `.713235`, so continuous loss improvement does not
yet establish discrete arithmetic convergence. Job `214743` resumes MEAN with
optimizer state from 20k to total 30k, retaining LR `1e-4` and all other settings.
The original phase is preserved in `continuation_from_20000.json`,
`config_step_20000.yaml`, and `train_to_20000.log` inside that run.

Full-test representation evaluation of the MEAN hard-CE best (step 18500)
gives Hungarian one-to-one `159994/160000 = .9999625`, with 10000 examples per
symbol and all eight seen styles. All 16 codes are active; usage perplexity
is `15.99999986`. Only symbols `5`, `6`, `e` have mismatches (1, 2, 3 samples).
This measures the associated frozen REPO-MEAN epoch-49 V3, not the plus-net;
it is an oracle assignment fitted on the evaluation count table, not an
independently source-calibrated recognition score. The same frozen source is
used for MEAN codeRecon. Near-perfect semantic separation therefore does not
by itself guarantee that nearest-VQ regression learns the arithmetic operator.

Evidence: [mapping statistics](../../experiment_records/key_runs/20260924-1231__hex_k16_repo_mean_hardce_h2048x3_s0_20k/v3_best_1_mapping_evaluation.json)
and [per-symbol counts](../../experiment_records/key_runs/20260924-1231__hex_k16_repo_mean_hardce_h2048x3_s0_20k/v3_best_1_mapping.csv).
The run's `vis/v3_best_1_hungarian.png` aligns columns by Hungarian assignment;
`vis/v3_best_1_code_label.png` retains original atom order.

Addition-only re-evaluation of MEAN hard-CE `best_1.pt` (step 18500) reproduces
number/exact-code/LMCA `.992647`: 2160/2176 image triplets and 135/136 canonical
pairs. The only failing ordered pair is `0 + 12 = 12` (HEX `0 + c = c`), whose
16 image triplets predict 13 (`d`); reversed `12 + 0` succeeds. Evaluation CE
is `.015668886`. Source mapping was re-estimated on the original 512 train
pages, and eval reused the original seed and 16 images per pair. The run now
has `best_1_evaluation.json`, `best_1_addition_matrices.json`, and best-specific
heatmap/confusion/triplet plots tagged `best_1_step_18500`. Untagged historic
plots must not be presented as this checkpoint's results.

## projCodeRecon Acceptance And Diagnosis (2026-10-02)

Both formal jobs finished 20k. Accuracy below means number/exact-code/LMCA;
the three coincide in these evaluated checkpoints.

| Source | Loss-selected best | Best accuracy | Final accuracy | Final eval loss |
|---|---:|---:|---:|---:|
| REPO | 19000 | 51/136 = `.3750` | 35/136 = `.2574` | `2.03822` |
| REPO-MEAN | 20000 | 32/136 = `.2353` | `.2353` | `4.80053` |

Loss does decline overall (`7.4755 -> 2.0382`, `13.6622 -> 4.8005`), but does
not translate into a reliable discrete operator. This is not evidence that
the task lacks a learnable solution or that the encoder's symbols collapsed.

### Implementation Audit

`scripts/diagnose_projected_coderecon.py` independently checks raw encoder
projection, nearest projected atom assignments, and the prediction-gradient
formula on the saved best models. Both projection buffers exactly equal their
initialized S, including latest checkpoints (max drift 0). All V3 parameters
remain non-trainable. All 85 unit tests pass on a SLURM compute node.

For prediction `r`, nearest atom `q`, target atom `e_c`, and batch size B:

```text
L = mean((q - e_c)^2) + .1 mean((r - stopgrad(q))^2)
STE gradient wrt r = 2/(B*d) * ((q - e_c) + .1*(r - q))
```

Actual autograd agrees within `2e-9`; nested STE does not double or sever the
gradient. Train/eval/LMCA all use the projected dictionary. No implementation
mismatch was found in those checked paths.

There is a batching pitfall: 136 training entries with batch 128 and
`drop_last=False` give `[128,8]` batches each epoch. Half the optimizer updates
use just 8 examples, and all periodic 500-step training-loss records coincide
with the small batch. Sampling remains uniform in expectation, but noise and
per-update sample weights differ substantially. This was missed in the initial
configuration review; future matched tests should use batch 136 or a constant-
size sampler, not silently reinterpret existing runs as batch-128 training.

### Representation And Geometry

Balanced full seen-style test evaluation: 10000 pages, 160000 fragments,
10000 examples per HEX symbol. Projected Hungarian one-to-one is `.9995875`
(REPO) and `.9999625` (MEAN), with all 16 atoms active. The diagnostic's cached
136 training triplets have 100% image-to-majority-code agreement in both arms.

The first principal component explains **99.8879% / 99.9882%** of centered
projected-codebook variance. This near-line geometry is inherited from source
V3: its 512D codebook already has **99.8773% / 99.9863%** on the first PC.
Random projection did not turn that structure into eight independent symbol
coordinates. Along projected PC1 the REPO labels are:

```text
7, 2, 1, 3, 5, b, a, 8, 6, f, 4, 9, e, c, 0, d
```

The sign/order may reverse with PCA convention; it is not numerical order in
either direction. One-to-one identification therefore does not imply a smooth
arithmetic function in this input geometry. It does not preclude memorization.

### Cached-Image Controls (Engineering Only)

Each probe caches one actual source-training image triplet per relation, seed
1401. Targets are observed VQ codes, never numeric labels. Both arms have 408
cached fragments. Each condition trains from scratch for 5000 steps, AdamW LR
`1e-4`, decay 0, hidden layers `512x2`, with fixed V3/S/codebook. Paired 8D-input
conditions share initialization seed 7101 and, for tail batching, sample order.

| Probe | REPO final exact-code | MEAN final exact-code |
|---|---:|---:|
| Quantized MSE+STE, batches 128/8, commit .1 | `.1765` | `.1838` |
| Quantized MSE+STE, full 136, commit .1 | `.5956` | `.3897` |
| Raw MSE, batches 128/8, commit .1 | `.2059` | `.1765` |
| Raw MSE, full 136, commit .1 | `.6985` | `.4118` |
| Quantized MSE+STE, full 136, no commit | `.3309` | `.1765` |
| One-hot VQ-ID input, quantized MSE+STE, full 136, commit .1 | `1.0` | `1.0` |
| One-hot VQ-ID input, raw MSE, full 136, commit .1 | `1.0` | `1.0` |

The last two conditions change only the input representation/first-layer width
to 16D VQ-ID one-hot; hidden sizes, output dimension 8, target/prediction codebook
and commitment remain unchanged. Parameter count changes modestly (275464 to
283656), so this is not an exact parameter-count ablation. One-hot IDs are
encoder outputs, not digit labels. STE reaches the first checked perfect score
at step 750 in both; raw MSE at 750/1000. Both stay perfect through step 5000.
These are training-set feasibility probes, not new held-out scientific claims,
multi-seed evidence, or an exact reproduction of stochastic image training.

Simply deleting commitment is not supported: raw MSE grows to about
`1290/18986`. At the formal best checkpoints its weighted gradient norm on
incorrect pairs is only `4.79%/2.31%` of the prediction-gradient norm (although
directions often conflict). Therefore do not blame commitment weight alone.

### Next Decision

1. Correct the batch schedule first. The user-selected formal follow-up uses
   fixed batches of 64 with shuffled `drop_last=True` (registered below),
   retaining the same evaluation set and loss-based selection. Full-table 136
   remains an alternative, not the setting of this follow-up.
2. Treat fixed VQ codes as categorical symbols for the next input-conditioning
   control: one-hot VQ IDs or differentiable codebook-distance/RBF features.
   Keep the output as 8D content followed by the same nearest projected VQ.
   A raw-target MSE or raw+quantized MSE arm is useful, but changing loss alone
   was not sufficient in the 5k diagnostics above.
3. Do not enlarge the MLP, prolong the failed runs, or remove commitment first.
   The existing hidden capacity can solve the cached table rapidly when the
   inputs are well conditioned.

Hard one-hot input has no encoder gradient through its integer index; it is
appropriate for this frozen-V3 feasibility test but is not a drop-in solution
for later joint encoder training. A subsequent joint version needs an explicit
differentiable input surrogate and its own gradient-boundary tests. Also avoid
blindly whitening raw encoder vectors before VQ: it changes assignments and
can amplify noise in tiny-variance directions. No further formal runs were
submitted during this acceptance.

Raw diagnostic outputs are retained under each run's `optimization_diagnostic/`
and copied into its lightweight `experiment_records/key_runs/` record.

### Fixed-64-Batch Follow-up (2026-10-02)

Hypothesis: removing the 8-example tail updates improves optimization stability
without changing the projected code geometry or code-distance objective. Run
both REPO and REPO-MEAN from scratch for 20k steps; not a continuation or a
one-hot/raw-MSE intervention. Configs:

- [REPO batch64](../../configs/hex_k16_repo_projCodeRecon_d8_h512x2_20k_bs64_drop_last.yaml)
- [MEAN batch64](../../configs/hex_k16_repo_mean_projCodeRecon_d8_h512x2_20k_bs64_drop_last.yaml)

Only training batch size (128 -> 64), `train_triplet_drop_last: true`, and run
names differ from the original configs. All 136 ordered pairs remain eligible;
each freshly shuffled epoch yields 64 + 64 samples and skips its last 8. Thus
20k steps process 1.28M triplets versus 1.36M in the old 128/8 schedule. This
compares batch size and removal of small-tail updates, not equal image budgets.
V3/S/codebook frozen, projection seed 0, MLP512x2, LR1e-4, MSE+STE plus .1
commitment unchanged. Evaluation retains all 2176 deterministic image triplets
(16 per pair), every 500 steps; visual examples every 2000 and at selected best.

Acceptance: every optimization batch must be 64; V3/S must remain unchanged;
report loss-selected best and final number/exact-code/LMCA, MSE and commitment
against the archived 128/8 runs. Compare loss trajectories, not only a peak
accuracy. There is no claim of improvement until formal results are complete.
Job IDs and run directories are tracked in [Active Runs](../ACTIVE_RUNS.md).

## Evidence

### Native codeRecon On Rank-Regularized HEX V3 (2026-10-08)

Question: can the user-provided rank-regularized MEAN V3 checkpoints support
native 512D code reconstruction with the original 2048x3 addition MLP? These
are frozen-source operator probes, not joint training or projected codeRecon.
RANK2/RANK4 are V3 rank-regularization targets, not content dimensions or atom
counts. Both sources remain C512/S512/K16; no new rank loss enters V5 training.

Use the current **validation macro-atom-purity best** from each requested run,
not its separate best-validation-total-loss checkpoint:

| Source | Fixed source checkpoint | Source val macro purity | V5 config |
|---|---|---:|---|
| `20261008-1623__VVI-HEX-K16-MEAN-RANK2-S0` | `cp_best_macro_atom_purity_epoch59.pt` | `.9999812556` | [RANK2](../../configs/hex_k16_mean_rank2_codeRecon_h2048x3_20k.yaml) |
| `20261008-1623__VVI-HEX-K16-MEAN-RANK4-S0` | `cp_best_macro_atom_purity_epoch58.pt` | `.9999812531` | [RANK4](../../configs/hex_k16_mean_rank4_codeRecon_h2048x3_20k.yaml) |

Matched V5 protocol: from-scratch MLP2048x3, identity operation space, source
V3/codebook frozen, LR1e-4, seed0, no symmetry, no image reconstruction, no CE,
no raw-target loss, no L1 and no target-direction gradient. Objective:

```text
e_a,e_b,e_c = frozen_source_VQ(frozen_encoder(x_a,x_b,x_c))
raw = MLP(concat(e_a,e_b))                         # 512D
pred = STE_nearest_source_VQ(raw)
L = MSE(pred, stopgrad(e_c)) + 0.1*MSE(raw, stopgrad(pred))
```

Use all 136 ordered no-carry HEX pairs, independent seen-style image sampling,
training batch64 with shuffled drop-last (never an 8-example tail), 20k steps.
Evaluation every500 uses 16 deterministic image triplets/pair (2176 total);
examples/confusion every2000 and at the loss-selected best. Save latest/best_1.
Source checkpoint paths are pinned in the resolved config. Diagnostics include
number/exact-code accuracy, LMCA, MLCCR16, MSE and commitment separately.

Acceptance: verify source checkpoint state keys/values match the instantiated
model, frozen V3/codebook equality, finite objective, nonzero plus gradients,
and 64 samples for every smoke step. Report selected and final metrics; perfect
table learning means LMCA=1 and image accuracy near the source perception
ceiling. This seed-0 screen is not a causal rank ablation against historical
MEAN codeRecon: source epochs/checkpoint selection and the old 128/8 batching
also differ. Do not change the rank configs or source V3 jobs.

Registered runs: `20261008-2208__hex_k16_mean_rank2_codeRecon_h2048x3_bs64_s0_20k`
and `20261008-2208__hex_k16_mean_rank4_codeRecon_h2048x3_bs64_s0_20k`.

Reviewed 2026-10-10: both probes completed 20k. RANK2 loss-selected
`best_1@12500` reaches number/exact-code/LMCA `1.0` and remains perfect at 20k.
RANK4 `best_1@18000` also reaches all three `1.0`, but latest regresses to
`.654412` (89/136 pairs). These are native C512 codeRecon operators, not
projected8D probes. Use RANK2 best for the new
[RQ4 adaptation pair](RQ4_AGUSA.md#hex-rank2-native-coderecon-adaptation-2026-10-10).
The older C128 categorical-versus-latent result is not a universal negative on
nearest-VQ addition.

The prior batch64 projCodeRecon runs completed20k: REPO best/final number,
exact-code and LMCA `.669118` (91/136), loss `.266452`; MEAN `.404412`
(55/136), loss `2.587007`, both selected at20k. Removing small-tail updates
helped relative to the archived 128/8 runs but did not solve the full table.

### projCodeRecon: Frozen Random Projection (2026-10-02)

MEAN codeRecon finished the registered 30k continuation: best/peak step 28000
number/exact-code/LMCA `.845588` (115/136), eval loss `.205505`; final 30k
`.794118` (108/136), loss `.238221`. This is better than the 20k selected
`.588235`, but still far below matched hard-CE `.992647`. REPO codeRecon's
selected result remains `1.0`. There is no further continuation in this batch.

Hypothesis: 8D random-projected codebook geometry permits code reconstruction
with a small `512x2` MLP, particularly on REPO-MEAN. New method **projCodeRecon**:

```text
S[512,8] ~ Gaussian(0, variance=1/512), fixed; E8 = E512 @ S
z_i = frozen_encoder(x_i); k_i = argmin_k ||z_i @ S - E8[k]||^2
e_i = E8[k_i], for i in {a,b,c}
raw = MLP_512x2(concat(e_a,e_b))
pred = STE_nearest(E8,raw)
loss = MSE(pred, stopgrad(e_c)) + .1 MSE(raw, stopgrad(pred))
```

S and all V3 weights/codebook remain frozen; only the MLP trains (275464
parameters). S is saved with the addition model, not re-fitted at eval. This
uses raw encoder outputs projected **before** image VQ, not projected 512D
nearest-code assignments. Mapping, LMCA and image accuracy therefore use the
projected dictionary consistently. Decode examples by original atom ID, not
by a pseudoinverse of S. No reconstruction, CE, L1, or symmetry loss.

Two source checkpoints are unchanged: REPO epoch 199 and REPO-MEAN epoch 49.
Both runs use projection seed 0, training seed 0, LR `1e-4`, batch 128, 20k
steps, all 136 ordered pairs, and 16 eval image triplets per pair. Eval every
500 steps; examples/confusion every 2000 plus loss-selected best. Only latest
and best_1 checkpoints are retained. This changes both geometry and network
capacity; a gain cannot be attributed to dimensionality alone without another
capacity-matched control. Report projected mapping health as well as best/final
addition accuracy, LMCA, MSE and commitment. Projection seeds are not tuned on
eval accuracy. Configs are `hex_k16_{repo,repo_mean}_projCodeRecon_d8_h512x2_20k.yaml`.

| Branch | Formal evidence | State |
|---|---|---|
| Direct C512 nearest-VQ MSE+L1 | best full-table number `.4026`; small-split train `.6957` with weak held-out pairs | partial |
| C512 hard target-VQ CE | number around `.658`, exact-code `.593` | supported teacher family |
| K104 native D4/D8 regression | test-style number about `.048/.091` | observed-alias objective not supported |
| C128 Teacher A, code logits + hard CE | selected checkpoint number `.7662`, exact-code `.6190` | teacher gate passed |
| C128 Teacher B, 128D nearest-VQ MSE+L1+commit | selected number `.3117`, exact-code `.2814`; diagnostic peaks `.3723/.3506` | teacher gate failed |

## Matched Teacher Test

Teacher A is fixed evidence: C128/K26, `2048x3`, LR `1e-4`, all 231 A-U
relations, no symmetry, hard target-VQ CE, 20k steps.

Teacher B changed only the operator target:

- `prediction_mode: content`, identity operation space, 128D output.
- Quantize with nearest neighbor against the same frozen K26 source codebook.
- Optimize MSE+L1 on the hard STE output plus explicit prediction commitment.
- Use the same V3 checkpoint, `2048x3` capacity, LR, batch/data split, seed,
  evaluation interval, and 20k budget as Teacher A.
- Apply the same gate: number accuracy at least `.60`, exact-code at least `.50`.

Teacher B completed 20k steps. Its selected minimum-loss checkpoint is step
18000 with number accuracy `.3117` and exact-code accuracy `.2814`; even its
separate diagnostic peaks remain below the `.60/.50` gate. Teacher B is therefore
excluded from adaptation. The matched evidence supports categorical teacher
learnability, while adaptation utility remains untested for latent dynamics.

## Longer-Term Test

If Teacher B fails while source semantics remain healthy, design a target that
is invariant to same-content aliases instead of increasing plus-net capacity.
