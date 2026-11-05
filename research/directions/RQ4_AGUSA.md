# RQ4 - Arithmetic-guided unseen-style adaptation

## Question

Can a label-free arithmetic relation learned on source styles adapt V3's visual
content encoder to color styles excluded from V3 pretraining?

The task is **Arithmetic-Guided Unseen-Style Adaptation (AGUSA)**. The initial
method is **Bidirectional Frozen-Operator Adaptation (BiFOA)**; the source-replay
follow-up is **Source-Replay Joint BiFOA (SRJ-BiFOA)**.

![AGUSA/BiFOA architecture](../../operation_manual/figures/arithmetic_guided_unseen_style_adaptation.png)

## Data And Frozen Components

- Source styles: black, blue, green, red, teal, purple, orange, brown.
- OOD styles: pink, salmon, gold, lime, cyan, magenta, gray, peru.
- OOD adapt/val/test contain 2048/512/2048 pages with independent seeds.
- Each page contains 26 same-style fragments; adaptation samples A-U arithmetic
  triples within one page.
- BiFOA freezes the plus-net, source K26 codebook, decoder, style head, and BatchNorm
  running statistics. Only the visual trunk and content head train.

## Registered Hypotheses

| ID | Hypothesis | Decisive comparison | State |
|---|---|---|---|
| RQ4-H1 | Frozen arithmetic dynamics improve OOD recognition beyond generic adaptation. | BiFOA vs zero-shot and Recon-only | not supported with or without source anchor at tested weights |
| RQ4-H2 | The target-side `c` gradient contributes independently. | BiFOA vs Pred-only | not supported with or without source anchor |
| RQ4-H3 | Latent nearest-VQ dynamics and categorical atom dynamics differ in adaptation utility. | Qualified Teacher B vs Teacher A | blocked by Teacher B gate |
| RQ4-H4 | Source replay preserves the source dictionary while arithmetic gradients adapt unseen styles. | SRJ arithmetic arms vs zero-shot, unanchored adaptation, and Recon-only | source/reconstruction stabilization supported; arithmetic-specific gain not supported |
| RQ4-H5 | Generic OOD self-reconstruction stabilizes the moving encoder beyond matched Pred-only. | Pred + OOD self-recon vs Pred-only | supported for 10k stability, not peak accuracy |
| RQ4-H6 | Operation-conditioned pixel consistency adds information beyond generic OOD reconstruction. | Pred + predicted-image recon vs Pred + OOD self-recon | not supported at weight 1 |
| RQ4-H7 | L1 geometry is responsible for part of BiFOA's late instability. | matched MSE-only BiFOA vs MSE+L1 BiFOA | not supported; curves and outcomes are effectively identical |
| RQ4-H8 | Categorical target-VQ CE is a more stable arithmetic constraint than latent MSE/L1. | matched target-VQ CE vs MSE-only and original MSE+L1 | partially supported at seed 0; strong late stability, sub-gate selected advantage |
| RQ4-H9 | Native V3 structure geometry on same-style OOD arithmetic triplets improves CE adaptation beyond reconstruction alone. | target-VQ CE + triplet recon, with vs without triplet V3 structure weight `.1` | not supported at seed 0 |

## Teacher Gate

Teacher A, hard-VQ-CE code logits, is complete. Its selected `best_1.pt` is step
16500 with eval loss `1.0481`, number accuracy `.7662`, and exact-code accuracy
`.6190`; it passes the `.60/.50` gate.

Teacher B is the matched C128 nearest-VQ content teacher defined in RQ2. It
failed the gate at selected number `.3117` and exact-code `.2814`, so it does
not enter adaptation. This blocks the Teacher A/B adaptation comparison without
weakening the registered Pred-only versus BiFOA test of the `c` gradient.

## Zero-Shot Gate

The fixed C128 source mapping reaches OOD test A-U accuracy `.4625` and A-Z
accuracy `.4915`, while seen-style A-U remains `.8232`. All 26 source codes are
active. The A-U result lies inside the pre-registered `[.30,.90]` interval, so
the task has a measurable domain gap without a floor or ceiling problem.

A later mapping audit qualifies this gate. Before adaptation, all 26 code
majority identities agree with the source mapping on seen test, but only 23 of
26 agree on OOD test (`B->L`, `C->U`, and `P->F` locally change majority
semantics). The Hungarian optimum nevertheless retains all 26 source identities,
so the fixed source decoder is still the globally optimal zero-shot assignment.
OOD fixed-mapping recognition is therefore a source-alignment metric, not an
assumption-free estimate of current code semantics.

## Mapping-Corrected Replication

The source-weight 30 and 100 SRJ-BiFOA arms are being replicated from the same
epoch-165 V3 and Teacher A for 10k steps. The intervention is unchanged; only
evaluation is corrected. At every eval, the current source code-majority mapping
is independently re-estimated, while the run-start mapping is reported under
explicit `fixed_*` names.

Because the adaptation validation pages use only OOD colors, each periodic row
also measures new-style arithmetic with deterministic triplets:

- `val_addition_number_accuracy`: prediction decoded by current source mapping.
- `val_addition_fixed_number_accuracy`: prediction decoded by run-start mapping.
- `val_addition_exact_code_accuracy`: predicted atom equals current observed `c` atom.

These curves occupy panel 4 of `adaptation_curves.png`. They are diagnostics and
do not enter the adaptation loss or checkpoint selection.

### Corrected replication result

Both 10k replications completed. The source-weight 100 arm is the cleaner result:
its label-free selected checkpoint at step 2500 raises OOD-test current-mapping
A-U from `.4625` to `.5185` and OOD Hungarian oracle from `.4915` to `.5327`.
Seen-style current A-U/oracle are `.8673/.8835`, above the `.8232/.8479`
baseline, with all 26 codes active. Source majority identity is nevertheless
`24/26`, so fixed accuracy remains an identity-retention control rather than the
main semantic endpoint.

New-style addition improves only modestly and transiently. For source-weight
100, OOD-val current/fixed/exact addition changes from baseline
`.4238/.4238/.3945` to `.4473/.4668/.4033` at the selected checkpoint, peaks
near step 2000, and falls to `.4307/.4385/.3623` by 10k. Weight 30 shows the same
pattern with more source remapping.

Therefore corrected metrics restored evidence for OOD content adaptation, but
not for arithmetic as its cause. This was the motivation for the later matched
reconstruction-only control documented below; that control ultimately did not
support an arithmetic-specific claim.

## Unanchored Seed-0 Result

Both Teacher-A adaptation arms completed 10000 steps and failed decisively.
Pred-only reduced OOD A-U accuracy from `.4625` to `.1215` and seen A-U from
`.8232` to `.1402`. BiFOA reduced them to `.1187` and `.1188`. The encoder's
relative L2 displacement was `3.05%` for Pred-only and `5.02%` for BiFOA,
while plus-net and codebook drift remained exactly zero. Thus the failure is
catastrophic encoder remapping, not operator or dictionary drift. The target
gradient is correctly connected, but does not have positive scientific value
without a source anchor under this setup.

## Source-Replay Joint BiFOA

SRJ-BiFOA uses two synchronized streams per optimization step:

- Source-style pages optimize the full original V3 objective and may update the
  encoder, decoder/style path, and VQ codebook.
- OOD same-style pages optimize bidirectional frozen-operator arithmetic; in
  the first ablation pair, OOD predictions cannot update the codebook and the
  plus-net remains frozen.
- Source BatchNorm statistics may update; OOD arithmetic runs in evaluation
  mode so unseen styles cannot rewrite BatchNorm running statistics.

The first unit-arithmetic pair used source-loss weights `30` and `100`, but was
stopped at steps 500/1500 after source assignment agreement collapsed to
`.0009/.0331`. Arithmetic gradients were still roughly 40-60 times larger than
source gradients, and source batch 8 did not match V3's original batch 32 EMA
regime. These are registered balance failures, not evidence against H4.

A 500-step fallback pilot restored source batch 32 and reduced both arithmetic
weights to `.01`. It retained 26 active codes, source A-U `.8344`, source oracle
one-to-one `.8636`, and assignment agreement `.885`; mean codebook atom drift
was `.502` rather than `30+`.

The matched 10k runs show that more steps are not the missing ingredient. The
original report called source weight 30 a weak positive and weight 100 a
promising near-gate result based on fixed source-mapping recognition. A direct
checkpoint audit retracts that interpretation:

| Checkpoint | Source/seen code-majority identity | OOD code-majority identity | Hungarian identity | Decisive remapping |
|---|---:|---:|---:|---|
| weight 30 `best_1@2000` | `24/26` | `23/26` | source/seen/OOD `24/24/24` of 26 | `S <-> P`; OOD also has local `C->U` |
| weight 100 `best_1@2500` | `24/26` | `24/26` | source/seen/OOD `24/24/24` of 26 | `S <-> P` |

Thus the recorded fixed OOD A-U values `.4720/.5073` and seen values
`.8147/.8497` are valid source-identity retention scores, but they do not isolate
content adaptation under a stable symbol dictionary. Neither selected
checkpoint supplies clean evidence for H4.

Both runs deteriorate after their early selected checkpoints. At step 10000,
weight 100 falls to OOD/seen A-U `.4575/.7115`, assignment agreement `.721`,
and mean atom drift `4.82`. The next experiment must use early stopping and a
smaller terminal target-gradient weight or LR schedule; directly extending the
10k latest checkpoint is not recommended as an optimization strategy.

The requested 100k continuations rule out a delayed recovery regime. From 10k
to 100k, source weight 30 falls from OOD/seen `.4772/.7946` to
`.4478/.6524`; source weight 100 falls from `.4575/.7115` to
`.3407/.5955`. Their final source oracle one-to-one scores remain `.813/.822`,
but assignment agreement falls to `.684/.630`. The dictionary is still largely
separable under a newly fitted permutation, while pretrained atom identity and
recognition quality continue to drift.

The direct 100k audit confirms majority-level remapping, not only fragment-level
assignment drift. Weight 30 retains `21/26` source/seen and `20/26` OOD
code-majority identities. Weight 100 retains `20/26` source/seen and `18/26`
OOD identities. Because the early selected checkpoints are also
mapping-confounded, neither early nor late checkpoint is a clean positive
adaptation result.

Formal adaptation runs now default to 10000 steps. Any extension beyond 10k is
registered as a separate continuation rather than silently changing the
original experimental budget.

The matched low-target-weight ablation establishes that early checkpoint
selection matters and that the `c` gradient is not the helpful part of the
current signal. Label-free validation selects Pred-only step 3000, where OOD
test A-U is `.5177` (`+5.52` points over zero-shot) and seen A-U is `.8762`
(`+5.30` points), with all 26 codes active. It selects BiFOA step 2500, where
OOD A-U is `.5065` (`+4.39` points) and seen A-U is `.8495`. BiFOA is therefore
`1.13` points below matched Pred-only, failing the registered H2 margin of
`+2` points in the opposite direction.

Both latest checkpoints are substantially worse: Pred-only ends at OOD/seen
`.4736/.7437`, while BiFOA ends at `.4082/.6337`. As target weight reaches
`.1`, BiFOA's assignment agreement falls faster and its final codebook mean
atom drift reaches `8.77`, versus `5.78` for Pred-only. OOD codebook updates
and plus-net updates remain disabled, so the moving codebook comes from source
V3 replay; the extra target-side encoder pressure makes that coupled trajectory
less stable. The frozen Teacher A is also imperfect, so target-direction updates
can turn its wrong predictions into self-reinforcing pseudo-targets for `c`.

## Reconstruction Add-on Ablation

The matched reconstruction arms start from the same pretrained V3 and Teacher A
as Pred-only. OOD self-reconstruction decodes each fragment's own hard content
atom with detached style and tests whether a generic target-domain perceptual
anchor stabilizes adaptation. Predicted-image reconstruction decodes
`pred_vq + stopgrad(style_c)` against observed `x_c` and tests whether the
arithmetic prediction has operation-conditioned pixel semantics. Both use a
frozen-for-OOD decoder and do not update plus-net or OOD codebook.

The decisive interpretation is comparative: if both help similarly, generic
reconstruction is the likely anchor; if predicted-image reconstruction exceeds
self-reconstruction by at least two OOD points and improves the addition curve,
that supports operation-conditioned pixel consistency.

Both seed-0 arms completed 10000 steps. The label-free objective selected
self-reconstruction at step 1000: OOD/seen test A-U `.5065/.8662`, below the
matched Pred-only OOD peak `.5177`. It selected predicted-image reconstruction
at step 3000: OOD/seen `.5206/.8795`, only `.28` OOD points above Pred-only and
`1.41` points above self-reconstruction. This misses the registered `+2`-point
incremental and H6 margins.

Predicted-image addition number/exact-code accuracy at selection is
`.4961/.4453`, essentially tied with Pred-only `.4941/.4414`; self-reconstruction
selection is lower at `.4668/.4189`. There is therefore no evidence that
decoding `pred_vq` adds a stronger arithmetic operator signal.

Self-reconstruction does pass the separate stabilization test. At 10k it ends
at OOD/seen `.5045/.8035`, source assignment `.7933`, and mean atom drift
`2.53`, all better than Pred-only latest `.4736/.7437`, `.7485`, and `5.78`.
Predicted-image reconstruction improves retention and drift too, but its latest
OOD `.4686` is slightly below Pred-only. H5 is consequently supported only as
a long-horizon stabilization claim, not as a higher selected-accuracy claim.

The combined self-reconstruction validation objective selected step 1000 even
though labelled OOD diagnostics peaked much later. This is a registered
objective-alignment limitation, not a reason to relabel-select a checkpoint.
All arms retain 26 active codes and zero plus-net drift; OOD codebook updates
remain disabled.

## Experiment Policy

A source anchor should normally prevent dictionary collapse. If code purity,
assignment agreement, active-code count, or usage perplexity nevertheless
deteriorates, do **not** immediately declare SRJ-BiFOA a scientific failure.
First treat it as a loss-balance failure: reduce the arithmetic MSE/L1 and
target-gradient weights, or strengthen the source V3 anchor, then rerun the
registered stability check. Only a stable, appropriately balanced run can
decide whether arithmetic provides useful adaptation signal.

Every future adaptation acceptance must additionally report fixed
`code->majority-label` agreement on source, seen, and OOD data. Fixed-mapping
recognition cannot support an adaptation claim when this agreement changes;
report current-mapping/Hungarian recognition alongside it. The same audit is
required retroactively for all AGUSA arms before their conclusions are reused.

## Original Seed-0 Design

| Arm | Trainable objective | Teacher dependence |
|---|---|---|
| Zero-shot | none | none |
| Recon-only | frozen-decoder reconstruction | none |
| Pred-only | `L_pred` through `a/b` encoder paths | run for each qualified teacher |
| BiFOA | `L_pred + w(t)L_target` | run for each qualified teacher |

BiFOA uses encoder LR `3e-6`; `w(t)` is zero through step 1000 and warms to
`.25` over the next 4000 steps. No original V3 loss enters the main method.

## Success Gates

- Zero-shot OOD A-U accuracy must lie in `[.30,.90]`.
- BiFOA must improve over zero-shot by 5 points, Recon-only by 3 points, and
  the matching Pred-only teacher arm by 2 points.
- Seen-style retention may fall by at most 2 points; active A-U codes must be at
  least 19; plus-net drift and OOD-driven codebook updates must remain zero.
  Source-replay codebook motion is monitored separately.
- After seed 0 passes, add seeds 1 and 2. The paired hierarchical bootstrap 95%
  confidence interval lower bound must exceed zero.
- Pre-registered collapse fallback: encoder LR `1e-6`, target weight `.1`.

## Formal Queue

1. Run the matched source-replay Recon-only control before claiming arithmetic
   beats generic adaptation.
2. Treat Pred-only `best_1@3000` as the current arithmetic candidate; do not
   extend its latest checkpoint.
3. Do not replicate the reconstruction add-ons yet: neither improves selected
   OOD accuracy by the registered margin at seed 0.
4. Then separately test a trainable plus-net and
   cautiously scheduled OOD codebook updates.
5. Select only through label-free validation objectives and registered health
   diagnostics; OOD test is read at step 0 and final only.
6. If Pred-only remains above Recon-only, replicate it with seeds 1 and 2 and
   run `scripts/analyze_agusa.py`.

## Frozen-Codebook Direct Triplet Reconstruction Replication

The mapping-corrected Teacher-A BiFOA setting is rerun with both source and OOD
codebook updates disabled. The plus-net remains frozen; full V3 scope keeps the
encoder, style path, and decoder trainable while source V3 page replay remains
active at weight `30`.

Jobs `165421` and `165422` differ only by direct self-reconstruction of sampled
OOD `a/b/c` images at weight `0` versus `1`. Reconstruction uses each image's
own encoder-produced hard content atom and style embedding, never the plus-net
prediction. This separates a perceptual anchor on the arithmetic data stream
from operation-conditioned predicted-image reconstruction. Both arms run 10k
steps and report refreshed-mapping recognition/addition, LMCA, MLCCR, source V3
losses, triplet reconstruction, and frozen-component drift. Their superseded
`165396/165397` run directories were deleted because the figures omitted the V3
structure sum, its four component losses, and commitment loss; they contain no
retained scientific result.

### Replication result

The direct-triplet reconstruction intervention is promising but transient. The
no-reconstruction arm selects step 2500 with OOD-test A-U `.4923` and ends
`.4491`, versus the `.4625` zero-shot baseline. Reconstruction weight `1.0`
selects step 4000 with OOD-test A-U `.5162` (`+5.37` points over zero-shot and
`+2.39` over the matched no-reconstruction arm) and ends `.4703`, still `+2.12`
points above the matched final control. Its selected OOD-val addition
number/exact-code accuracy is `.5029/.4453`, versus `.4600/.4268` without
reconstruction. Both arms retain 26 active codes and zero plus/codebook drift.

The gain is style-dependent: reconstruction improves gray, magenta, salmon and
slightly peru, hurts lime and gold, and barely changes cyan/pink. It changes the
decoder substantially and does not by itself establish arithmetic causality.
The next conservative loss test is `triplet_self_recon_loss_weight: 2.0` with
all other settings matched; do not increase the already-dominant source V3
weight or the saturated zero-valued V3 structure terms first. A matched
reconstruction-only control remains required.

### Weight-2 and reconstruction-only result

The matched seed-0 pair used frozen K26/Teacher-A components and the same
source replay, optimizer, batches, and 10k budget. One arm is BiFOA with direct
triplet reconstruction weight `2`; the other uses the new
`triplet_recon_only` mode with the same reconstruction weight and all arithmetic
loss weights set to zero. This pair tests whether the weight-1 gain is explained
by target-domain perceptual reconstruction alone or requires frozen arithmetic
dynamics. Jobs `165521/165522` run as
`20260827-1414__agusa_bifoa_v3w30_addw001_frozencb_tripletrecon_r2_s0_10k`
and `20260827-1414__agusa_tripletrecon_only_v3w30_r2_frozencb_s0_10k`.

The result does not support an arithmetic-specific benefit. BiFOA selects step
3000 with OOD-test A-U `.5074` and ends `.4415`; the arithmetic-free control
selects step 9000 with `.5082` and ends `.4924`. Thus selected OOD differs by
only `.08` point in favor of reconstruction-only, while the matched step-10000
gap is `5.09` points in its favor. Reconstruction-only also retains seen A-U
better at selection (`.8229` versus `.8080`). Both keep all 26 codes and have
zero plus/codebook drift.

Increasing reconstruction from weight `1` to `2` is not supported for BiFOA:
the weight-1 arm reached `.5162` selected and `.4703` final. Arithmetic briefly
raises OOD-val addition accuracy, but this does not translate into recognition
or retention and reverses late. The clean conclusion is that direct target-domain
reconstruction explains the observed adaptation in this family; frozen Teacher-A
dynamics add no demonstrated benefit at the tested weights.

## Prediction-Constraint Redesign

The next matched seed-0 pair returns to triplet reconstruction weight `1` and
source V3 replay weight `30`. The first arm changes only
`plus_l1_loss_weight: .01 -> 0`, retaining BiFOA's scheduled MSE target
direction. The second replaces all latent MSE/L1 arithmetic terms with
`.01 * CE(logits, k_c)`: Teacher A and K26 remain frozen, logits update only the
`a/b` encoder paths, and the observed target index supplies no `c` gradient.

This pair tests loss geometry before changing arithmetic-pair sampling. Sum- or
pair-balanced sampling is deliberately deferred so that a positive result can
be attributed to the prediction constraint rather than to a changed data
distribution.

### Seed-0 result

Removing L1 is a null intervention. MSE-only selects step 4000 with OOD-test
A-U `.5171` and ends `.4695`; the original MSE+L1 arm selects step 4000 with
`.5162` and ends `.4703`. The differences are `+0.09/-0.08` point, while the
addition, source health, code usage, and loss trajectories also overlap.

Target-VQ CE is materially more stable. Its label-free selected step 5000
reaches OOD-test A-U `.5271`, then retains `.5113` at step 10000. This is
`+6.46/+4.87` points over zero-shot at selected/final checkpoints and
`+1.00/+4.18` points over MSE-only. The final paired page-bootstrap CE-minus-MSE
95% interval is `[3.84,4.52]` points. Final OOD-val addition number/exact-code
also rises to `.5215/.4482`, versus `.4697/.4033` for MSE-only. LMCA stays
`.9048`, all 26 codes remain active, source majority identities remain `26/26`,
and plus/codebook drift is zero.

The result supports a treatment-arm stability claim, not yet an isolated CE or
arithmetic-specific adaptation claim. Target-VQ CE has no differentiable `c`
target, whereas MSE-only BiFOA retains the scheduled `c` gradient, so this
comparison changes both target geometry and target-side gradient flow. A matched
MSE-only Pred-only arm is required to isolate categorical CE from removing the
`c` gradient.

The selected advantage over MSE-only is only 1 point, below the registered
2-point incremental gate, and both arms include direct triplet reconstruction.
CE also moves the encoder more (`.141` relative L2 versus `.100`) and is
style-selective: final gains over zero-shot are largest for gray, magenta, and
salmon, while cyan and pink decline. Run a matched reconstruction-only weight-1
control and a matched MSE-only Pred-only arm before seed replication or a causal
arithmetic/CE claim.

## Same-Style Triplet V3 Structure Treatment

The next treatment is matched to
`20260828-1834__agusa_pred_targetvqce_v3w30_ce001_frozencb_tripletrecon_r1_s0_10k`
and adds only `triplet_v3_structure_loss_weight: .1`. Each OOD `(a,b,c)` shares
one unseen style, so the three images form a valid local V3 sample. The native
V3 content/style/sample/fragment hinge losses are applied to raw content, STE
hard content, and style embeddings; labels, commitment, and predicted-image
reconstruction are excluded.

The smoke calibration measured weighted source V3 / triplet reconstruction /
triplet structure / target-VQ CE at approximately `5.82/.149/.184/.035` on
step 1. Thus `.1` makes the new constraint comparable to the existing OOD
perceptual anchor while keeping it far below source replay. The formal decision
compares selected and final OOD recognition, addition, MLCCR, source retention,
and all five triplet-structure curves against the matched no-structure run.

The formal run selected step 4500 and reached OOD-test A-U `.5244`, ending at
`.5077`. The matched no-structure CE run reached `.5271/.5113`; both differences
favor the control by less than half a point. All 26 codes remain active and the
frozen plus/codebook have zero drift. The `.1` local structure treatment is
therefore healthy but unsupported as an improvement at seed 0.

The next matched arm removes `triplet_self_recon_loss_weight: 1` while keeping
target-VQ CE `.01` and source replay unchanged. This isolates whether frozen
categorical arithmetic alone can adapt OOD content, without target-domain pixel
reconstruction or triplet structure.

## 2026-09-08 Checkpoint-Level Post-hoc Audit

The complete audit is under
[`runs/posthoc/20260827_onward/`](../../runs/posthoc/20260827_onward/index.md).
It re-evaluates all eight complete AGUSA runs from 2026-08-27 onward on the full
balanced OOD test set. Each of the 208 `style x letter` cells has 256 images.
Source majority and Hungarian mappings are rebuilt independently at initial,
label-free-selected best, and final checkpoints.

The recognition numbers below are A-Z aggregates over all eight OOD styles and
therefore differ from the earlier A-U summaries:

| Treatment | Best step | OOD initial | OOD best | OOD final | LMCA best/final |
|---|---:|---:|---:|---:|---:|
| BiFOA, no recon | 2500 | .4915 | .5153 | .4625 | .9048/.9048 |
| BiFOA, recon 1 | 4000 | .4915 | .5373 | .4844 | .9048/.9048 |
| BiFOA, recon 2 | 3000 | .4915 | .5300 | .4540 | .8442/.9048 |
| Recon-only, recon 2 | 9000 | .4915 | .5212 | .5055 | .9048/.9048 |
| BiFOA MSE-only, recon 1 | 4000 | .4915 | .5370 | .4831 | .9048/.9048 |
| Target-VQ CE, recon 1 | 5000 | .4915 | **.5453** | **.5228** | .9048/.9048 |
| Target-VQ CE + structure .1 | 4500 | .4915 | .5438 | .5191 | .9048/.9048 |
| Target-VQ CE, no recon | 500 | .4915 | .5440 | .5222 | **.9351/.9351** |

All treatments reach an early selected improvement, from `+2.38` to `+5.38`
points. Embedding-distance BiFOA then loses the gain by step 10k, including the
reconstruction arms. Target-VQ CE is markedly more stable: with, without, or
with an extra triplet-structure term, final A-Z recognition remains about
`.519-.523`. The local structure term remains a null addition. Reconstruction-
only weight 2 ends above initial but below the categorical arms.

This audit strengthens the stability advantage of categorical target-VQ CE but
does not yet isolate arithmetic causality. The no-reconstruction CE arm is as
strong as CE plus reconstruction, but both also contain source replay. A matched
source-only continuation is still required before assigning its gain to the
frozen operator.

The matrices reveal strongly non-uniform adaptation. Salmon, magenta, and gray
provide most of the best-checkpoint gain; pink and cyan remain near zero and are
essentially unrepaired. B, C, and K tend to improve most, while N, P, and T
often regress. Aggregate accuracy therefore hides both severe style floors and
letter-specific tradeoffs.

LMCA does not explain the late recognition decay. Initial LMCA is `.8571`; seven
arms finish at `.9048`, and no-reconstruction target-VQ CE finishes at `.9351`.
The recon-2 BiFOA selected checkpoint briefly falls to `.8442` before recovering.
Even when aggregate LMCA is unchanged, its wrong-pair set turns over: common
post-adaptation failures include `A+B/B+A (B->H)`, `D+N (Q->U)`,
`G+H (N->H)`, and `H+I/I+H (P->J)`. Several red cells marked `P->P*` predict a P-majority atom that
is not P's current label-majority target atom. The pair grids, rather than the
scalar alone, are the source of truth for these failure modes.

The reconstruction grids are diagnostic rather than a metric. They show many
outputs becoming a canonical gray glyph instead of preserving the OOD color and
noise pattern; `enc:X` often tracks the reconstructed glyph even when X is the
wrong source-Hungarian label. This separates image-to-atom assignment errors
from decoder rendering errors and also warns that background-dominated pixel MSE
can look healthy without faithful style reconstruction.

A matched source-replay reconstruction audit rules out an OOD-only or post-hoc
plumbing explanation. Seen-style originals have the expected eight source
colors, but initial, selected, and final reconstructions are also mostly
gray/sepia. Direct style-vector ablations worsen reconstruction, so the decoder
does consume the style embedding; it simply does not preserve hue as a useful
style coordinate. This is a source-V3 reconstruction limitation that predates
AGUSA. It also means triplet reconstruction cannot currently be cited as
evidence of new-style rendering, only as a pixel-space adaptation anchor.

## HEX V2 Repair-Domain Adaptation

The corrected HEX V2 renderer and the semantic REPO C512/K16 checkpoint define a
fresh AGUSA branch that is not pooled with the historical uppercase/color-bug
runs. Its source operator
`20260924-1231__hex_k16_repo_hardce_h2048x3_s0_20k/best_1.pt` is a perfect
teacher on all 136 ordered no-carry pairs: selected number accuracy, exact-code
accuracy, LMCA, and MLCCR16 are all `1.0`.

The seed-0 formal treatment freezes the teacher and K16 codebook, opens the V3
encoder and decoder, and optimizes:

```text
L = 30 * L_source_V3
  + 0.01 * CE(teacher_logits(a,b), current_target_atom(c))
  + 1.0 * L_OOD_triplet_self_reconstruction
```

OOD triplets come from one unseen-style HEX page, so their three observed
fragments share style. Reconstruction uses each observed fragment's own current
content atom and style embedding; it does not decode the teacher prediction.
Seen-style source replay uses the full native V3 loss. All source mappings are
re-estimated from balanced HEX source pages at every evaluation.

Hypothesis H10: with a perfect frozen arithmetic operator and corrected renderer,
target-VQ CE plus observed-triplet reconstruction improves current-map OOD HEX
recognition over the full-test zero-shot baseline `.6720` (the 8-page smoke estimate was `.6406`) without reducing
seen-style recognition, MLCCR16, or active-code count. The formal 10k run is
`20260924-1943__hex_agusa_repo_pred_targetvqce_v3w30_ce001_tripletrecon_r1_s0_10k`
(job `207228`). Checkpoint selection remains label-free validation objective;
recognition and arithmetic accuracies are diagnostics only.

### H10 Result

Job `207228` completed all 10k steps. The label-free selected checkpoint is
step 10000, identical to `latest.pt`:

| Metric | Baseline | Step 10000 | Change |
|---|---:|---:|---:|
| OOD-test current-map recognition | .6720 | .7284 | +.0564 |
| Seen-test current-map recognition | .9997 | .9901 | -.0097 |
| OOD-val addition number accuracy | - | .6963 | - |
| OOD-val exact-code accuracy | - | .6641 | - |
| Active content codes | 16 | 16 | 0 |
| Usage perplexity | 15.50 | 15.71 | +.21 |
| LMCA / MLCCR16 | 1.0 / 1.0 | 1.0 / 1.0 | 0 |
| Source assignment agreement | 1.0 | .9873 | -.0127 |

The plus-net and K16 codebook have zero drift. Encoder relative L2 drift is
`.1404`; decoder relative L2 drift is `.3789`. OOD validation recognition
also improves `.6943 -> .7515`, while its label-free objective falls
`.6692 -> .2010`.

H10 is supported for this **combined treatment** at seed 0: adaptation gains
5.64 OOD points, preserves all 16 symbols, and costs less than one seen-style
point. It does not yet establish an arithmetic-specific benefit because target-
VQ CE and OOD triplet reconstruction are both active. The next decisive controls
are matched HEX reconstruction-only and CE-only runs from the same source
checkpoint, followed by additional seeds only if the comparison is informative.

## HEX RANK2 Native codeRecon Adaptation (2026-10-10)

H11: a reliable native-content operator can support unseen-style adaptation;
adding same-style triplet structure may improve retention/recognition beyond
the identical reconstruction-anchored arithmetic treatment. This is not a
matched CE-versus-MSE test: source V3 also changes to RANK2.

Source V3 is MEAN-RANK2 macro-best epoch 59. Teacher is
`20261008-2208__hex_k16_mean_rank2_codeRecon_h2048x3_bs64_s0_20k/best_1.pt`,
selected at step 12500: number, exact-code and LMCA are all `1.0` on 2176 image
triplets / 136 ordered HEX pairs. No labels enter adaptation losses.

| Arm | Config | OOD triplet recon | OOD structure |
|---|---|---:|---:|
| codeRecon + recon | [base](../../configs/hex_rank2_codeRecon_adapt_recon1_10k.yaml) | 1 | 0 |
| codeRecon + recon + structure | [structure](../../configs/hex_rank2_codeRecon_adapt_recon1_tripletv3s01_10k.yaml) | 1 | .1 |

Both start from the same V3/teacher, seed 0, train 10k steps at V3 LR `3e-6`,
source page batch 32 and OOD page batch 8 with 8 same-page triplets per page.
Teacher and codebook (parameters and EMA) stay frozen; encoder and decoder train.
Source replay weight 30 includes the native RANK2 regularizer. Arithmetic uses
prediction/target MSE `.01/.01` from step 1, prediction commitment `.001`, and
no L1/CE/predicted-image reconstruction. The only arm difference is the four-term
OOD structure weight; rank is not added to that triplet term.

Selection uses each arm's label-free validation objective, never test accuracy.
At best and latest, compare current-map OOD recognition, OOD addition accuracy,
LMCA, MLCCR16, oracle one-to-one, seen recognition and reconstructions. Record
zero teacher/codebook drift and report the initial/best/final states together.
Treat a >=2-point OOD improvement of structure over no-structure, with <=2-point
seen loss and all 16 codes retained, as seed-0 support; then consider extra seeds.
Without a matched reconstruction-only RANK2 control, do not attribute either
arm's gain solely to arithmetic.

Engineering validation: 93 unit tests and both 10-step RTX 5000 Ada smokes passed,
including directional gradient equivalence, encoder/decoder updates, native rank
loss and exact teacher/VQ-state preservation. Smoke is not scientific evidence.
Formal job/run IDs are maintained in [Active runs](../ACTIVE_RUNS.md).

### H11 Acceptance (2026-10-17)

Both jobs `224225/224226` completed 10000 steps with all 21 expected evaluation
rows (`1,500,...,10000`), finite objectives, and best/latest evaluations. Best
means minimum label-free validation objective, not maximum test recognition.
Recognition below uses each checkpoint's current source mapping and the complete
32768-fragment OOD test; addition diagnostics use 1024 fixed OOD-val triplets.

| Metric | Initial | No structure: best@6000 | No structure: final | Structure .1: best@7000 | Structure .1: final |
|---|---:|---:|---:|---:|---:|
| OOD-test current recognition | .850647 | .878906 | .860901 | .867462 | .852051 |
| Seen-test current recognition | .999988 | .999725 | .992950 | .999494 | .992769 |
| OOD-val addition number | .821289 | .856445 | .830078 | .844727 | .827148 |
| OOD-val addition exact code | .798828 | .849609 | .831055 | .834961 | .830078 |
| OOD-val triplet recon MSE | .116721 | .062337 | .060342 | .061691 | .058312 |

All logged LMCA/MLCCR16 values and current-versus-initial source majority mapping
agreements remain 1.0. Plus/VQ drift and plus gradients remain zero; encoder and
decoder gradients are nonzero. All 16 codes remain active. This is not global
codebook collapse or majority-identity permutation. It is worsening per-image
assignment/generalization in later training. Selected gains over zero-shot are
2.83 and 1.68 points; structure is 1.14 points worse than its matched control,
so the registered >=2-point structure improvement is not supported at seed 0.
Neither arm isolates arithmetic from reconstruction.

The structure arm trades small reconstruction improvement for worse semantics
after selection: from 7k to 10k, validation recon `.061691 -> .058312`, but
prediction objective `.014120 -> .017913` and source V3 total
`.026792 -> .038273`. OOD-test recognition falls 1.54 points. Its validation
structure sum is approximately flat (`1.89098 -> 1.90220`), not approaching zero.
The no-structure arm shows the same late regression pattern.

OOD-test style breakdown for the structure arm:

| Style | Initial | Best@7000 | Final@10000 |
|---|---:|---:|---:|
| cyan | .500244 | .655029 | .492920 |
| gold | .999268 | .994629 | .994385 |
| gray | .998047 | .997559 | .988770 |
| lime | 1.000000 | .998535 | .989258 |
| magenta | .986816 | .983398 | .963623 |
| peru | .999512 | .997559 | .994873 |
| pink | .327881 | .326172 | .409424 |
| salmon | .993408 | .986816 | .983154 |

The fixed 8-page visual grid is not a full-test estimate. Its structure-arm
reconstruction MSE improves `.112415 -> .066538 -> .062806` at initial/best/final,
yet gray reconstructs purple, magenta orange, and cyan/pink include wrong digits.
Incorrect code annotations identify a content-path problem; correct-code but
wrong-hue examples implicate the style/decoder path as well. Code inspection
confirms style is passed to `model.decode` and triplet recon does not detach it
or freeze the decoder. Final decoder relative parameter drift is `.56595`;
this is not evidence of an untrained decoder. OOD eval mode freezes BN statistics,
not parameter gradients. Residual hue error already exists before adaptation.

Read-only checkpoint audit on a SLURM GPU confirms exact teacher and complete VQ
state equality at best/final (not only rounded drift logs). On the same 8 visual
pages, structure-final reconstruction MSE `.062806` becomes `.058830` when a
label-using oracle substitutes the correct current source-majority atom. This
diagnostic never trains the model. Correcting discrete content alone therefore
does not remove most pixel error; residuals include rendering and image noise,
so they must not all be attributed to hue alone.

The MEAN decoder averages style over 3 fragments during triplet training but
16 during grid rendering. Evaluating all 136 triplets of each of these pages
gives MSE `.063001` with triplet-mean style versus `.062185` with page-mean style
at structure-final. The grid actually uses the slightly better variant, making
pooling mismatch an unlikely main explanation on these examples. This is a small
fixed-page diagnostic, not a full-domain or causal normalization ablation.
Audit [statistics](../../experiment_records/posthoc/20261017_rank2_acceptance/audit.json)
and [reproduction script](../../experiment_records/posthoc/20261017_rank2_acceptance/audit.py)
are retained; the script requires a SLURM GPU and must not run on the login node.

Decision: do not automatically extend the unchanged joint objective to 20k.
Prefer the no-structure best as the current reference. Separate rendering from
content adaptation before another long run: measure foreground color error and
test source-replay/normalization tradeoffs; consider a registered style-head/
decoder-only reconstruction phase with content trunk/head, VQ and teacher frozen,
retaining source replay. This would test rendering without sacrificing already
learned content assignments. No new training was submitted during acceptance.

### H12 Recon3 And Decoder LR (2026-10-17)

The user authorized a fresh matched 20k pair, not continuation from the degraded
10k checkpoints. H12a asks whether increasing target-domain reconstruction priority
improves rendering without losing symbols. H12b asks whether an independently
larger decoder LR helps under the same reconstruction weight.

| Arm | Config | Triplet recon | Encoder LR | Decoder LR |
|---|---|---:|---:|---:|
| A: recon3 | [A](../../configs/hex_rank2_codeRecon_adapt_recon3_20k.yaml) | 3 | 3e-6 | 3e-6 |
| B: recon3 + faster decoder | [B](../../configs/hex_rank2_codeRecon_adapt_recon3_declr1e5_20k.yaml) | 3 | 3e-6 | 1e-5 |

Both use seed0, the same RANK2 epoch59 V3 and native codeRecon best@12500,
source replay30 with native rank regularization, two arithmetic MSE directions
`.01/.01`, target weight1 from step1, commitment `.001`, and structure/L1/CE0.
Encoder/style head and decoder train, teacher and VQ parameters/EMA stay frozen.
Source/OOD batch sizes, BN handling and input streams are unchanged. Both configs
explicitly split decoder optimizer parameters; A's equal-rate updates are tested
to match the historical single V3 group exactly. No extra reconstruction target,
supervised color label, or foreground-weighted training loss is introduced.

Budget: 20000 steps, eval every500, fixed OOD visual bundles before training,
every2000 and at label-free selected best. Save latest and best_1 only. Keep 10k
scalar/example snapshots to separate the first 10k from extension behavior.
Best checkpoints are selected by each run's combined label-free validation
objective. Compare individual unweighted loss terms, not aggregate objectives
across recon1/recon3. The 20k A/B comparison is budget matched; comparisons to the
old 10k run must distinguish matched-step validation from longer-budget results.

New input-derived foreground RGB/chroma diagnostics reuse VVI's mask protocol
on fixed example pages, with per-style curves and valid counts. They are small
diagnostic samples, not a full-domain color-success estimate. Inspect both best
and final reconstructions, OOD recognition/addition, source retention, LMCA and
MLCCR16; require exact zero teacher/VQ drift. Lower pixel/color error accompanied
by worse recognition is a tradeoff, not an unqualified adaptation improvement.
For H12b, compare A/B at the same steps as well as label-free best/final; extra
seeds or full-validation color evaluation are needed before a general claim.

Formal run/job IDs were registered in Active after smoke and are now in
[Archive](../ARCHIVE.md); see the acceptance below.

### H12 Acceptance (2026-10-18)

Jobs `232377/232378` completed all 20k steps and are now archived. A's loss-selected
best@16500/final OOD-test current recognition is `.837799/.825531`, and B's
best@14000/final is `.813873/.750275`; initial was `.850647`. Seen best/final is
`.994669/.991575` for A and `.993919/.912063` for B. Teacher and complete VQ state
are exactly unchanged; LMCA/MLCCR16 and current majority identity agreement
remain 1.0. This is encoding regression, not majority dictionary permutation.

Rendering improves on a balanced diagnostic sample, so the runs are not a null
reconstruction result: selected OOD foreground chroma RMSE is `.13329/.12124`
for A/B versus `.15056` at the previous recon1 selected checkpoint. However,
gray/magenta and other colors remain wrong. Faster decoding and greater pixel
priority trade off against semantic and source-domain health.

The user's old-style-vector hypothesis was tested with current page-mean style
centroids, replacements, correct-content interventions, temporary latent fitting,
gradient measurements and BN controls. New styles often have undesirable nearest
old centers (e.g. magenta/brown, gray/purple), but remain several within-style
radii away and contain information that improves over substituting old centers.
The evidence supports a style geometry/readout and optimization tradeoff, not a
claim of exact style collapse. See the canonical
[acceptance and mechanism report](../../experiment_records/posthoc/20261018_rank2_style_audit/README.md)
for numerical controls, limitations, scripts, data manifests and figures.

Decision: do not extend unchanged or escalate reconstruction/LR again. Next
isolate decoder/style adaptation with content/trunk, VQ and plus fixed and a
matched source rendering retention control; test BN or gradient balancing as
separate interventions. Diagnostic fitting was not a new formal experiment.

### H13 No-Replay Control (2026-10-19)

The user prioritizes removing source replay before isolating the color pathway.
Test whether source replay limits OOD rendering adaptation, and measure the cost
in source retention. This is one fresh seed-0 20k run paired with H12 A, using
[the no-replay config](../../configs/hex_rank2_codeRecon_adapt_noreplay_recon3_20k.yaml).
The only semantic config change is `source_replay_enabled: false`. Initialization
is the same RANK2 epoch59 V3 and codeRecon best@12500, not an adapted checkpoint.
Encoder/decoder LR stays `3e-6`, triplet reconstruction weight3, arithmetic MSE
weights `.01/.01`, target weight1, commitment `.001`, no structure/L1/CE.
Teacher and complete VQ state stay frozen; encoder and decoder train.

Removing replay removes both the full source loss and source train-mode BN
updates. OOD remains in eval mode with parameter gradients enabled, so all BN
running statistics stay at their initial values. This tests the complete replay
mechanism, not an isolated source-gradient intervention. Same seed does not imply
identical minibatch sequences: the removed source loader consumed shared RNG.
The retained `source_v3_loss_weight: 30` is inactive, not a residual source loss.

Source pages still provide current majority/Hungarian mappings and held-out
recognition, assignment agreement and full V3 loss diagnostics, all under
`no_grad`/eval. They cannot update weights/BN or select checkpoints. Unavailable
source training losses are null; weighted source loss and source grad norm are0.
Checkpoint selection remains the combined label-free OOD validation objective.

Compare A/no-replay at matched steps and selected best/final. Primary rendering
diagnostics are per-style foreground chroma/RGB and the fixed reconstruction
examples; also inspect source/OOD recognition, addition, LMCA and MLCCR16.
Require exact zero teacher/VQ drift. Better OOD color with worse source accuracy
is a retention tradeoff, not unconditional success. A single-seed result and
small visual color sample do not establish a general benefit. Register job/run
in [Active](../ACTIVE_RUNS.md) after CUDA smoke; do not extend automatically.

### H14 Original-Style V3-only OOD Baselines (2026-10-20)

H14 asks whether unsupervised full-page V3 fine-tuning can adapt HEX color
without an arithmetic operator, and whether decoder style pooling matters.
The user selected two matched arms: [page mean](../../configs/hex_rank2_v3only_ood_mean_10k.yaml)
and [fragment style](../../configs/hex_rank2_v3only_ood_fragment_10k.yaml).
Both strictly load the same RANK2 epoch59 source checkpoint; the sole model
intervention is the decoder's `page_mean` versus `fragment` style input.
Each records its own step0 reconstruction/recognition baseline. Since source
pretraining used page_mean, this is a fine-tuning pooling intervention, not a
comparison between separately pretrained architectures.

The audited upstream procedure is
[Tester.few_shot_ood](https://github.com/Irislucent/variance-versus-invariance/blob/bbbc7c9c26bda7170612814a407b76633cd22875/tester.py#L519):
train-mode encoder/decoder, frozen codebook, new-style pages, original full V3
objective, fresh AdamW LR1e-4. No replay or arithmetic. We explicitly use AdamW
weight decay0.01 and no scheduler. OOD batch32 pages, 16 fragments per page;
all encoder/style/decoder parameters and BN statistics adapt. All VQ parameters
and buffers remain exactly unchanged. The objective is recon + four structure
terms (each weight1) + native commitment weight0.1, relativity15. Extra RANK2
regularization is disabled. Raw style, not its page mean, feeds structure losses.

This is a transfer of the author's method to our HEX/RANK2 substrate, not a
literal replication of Table7: full OOD adapt split, 16 rather than 10 symbols,
mean-style/rank-pretrained checkpoint, and an explicitly registered 10000-step
budget rather than unspecified convergence or the public function's one-epoch
default. No labels or pseudo-labels enter the objective.

Evaluate step0/1/every250/final; render source and OOD reconstruction/code-match
bundles at baseline/every1000/final/selected best. Loss curves include raw and
weighted full V3 terms; color examples and per-style recognition are retained.
Current mapping is re-estimated on balanced source data before every evaluation.
Monitor source Hungarian, MLCCR16, active codes, perplexity, fixed/current
recognition and assignment retention. Neither source evaluation nor test data
updates parameters/BN. No addition model is instantiated, so no LMCA/addition
metrics or figures are fabricated.

Select `best_1` by OOD validation full-V3 loss only; retain `latest`. Full OOD
and seen test evaluation occurs at step0/best/final, not every evaluation.
Compare absolute best/final metrics and improvements over each arm's own
baseline. A rendering gain with lost source/content semantics is a tradeoff.
This pair cannot attribute effects to arithmetic or rank regularization.
No automatic extension, LR adjustment or source replay is authorized by this
protocol; interpret it first, then register a new intervention.

Formal submissions on 2026-10-21: mean job241063,
`20261021-0813__hex_rank2_v3only_ood_mean_s0_10k`; fragment job241064,
`20261021-0813__hex_rank2_v3only_ood_fragment_s0_10k`.
Both 10-step CUDA smokes and the 103-test suite passed before submission.
Earlier jobs240097/240098 were canceled for a source/OOD plot-title correction;
no scientific result is retained from those short attempts.

### H14 Acceptance (2026-10-21)

Both arms completed10k with full expected metrics/checkpoints. Selected mean
and fragment OOD-test current recognition is `.998840/.999756` from `.850647`;
seen recognition is `.981175/.980244` from `.999988`. Native VQ state is exactly
unchanged, all16 codes remain active, and current majority identities/MLCCR16
stay healthy. New-color rendering improves strongly but source rendering degrades.

The [acceptance and color-retention report](../../experiment_records/posthoc/20261021_v3only_color_retention/README.md)
contains the full-test numbers, balanced foreground errors, style geometry,
crossed encoder/decoder counterfactuals and controlled BN probes. They support
unanchored style-side co-adaptation, including partial old/new cluster overlap,
changed decoder readout and OOD-specific BN, rather than content-code collapse
or a universal new-style-to-old-vector collision. Restoring/recalibrating BN
alone does not recover old rendering without an OOD tradeoff.

H14 establishes a strong arithmetic-free baseline, not an isolated causal
arithmetic ablation against older runs with different LR/BN/replay/objectives.
Next proposed control: retain this V3-only setup and mix a modest source-page
fraction into OOD training, anchoring old rendering and exposing BN to both
domains. No new formal run or continuation is submitted at acceptance.

### H15 Triplet-input V3-only Structure Ablation (2026-10-21)

The user prioritizes replacing the H14 fragment arm's full pages with OOD
addition triplets, WITHOUT performing addition. Both arms start fresh from the
same RANK2 epoch59 checkpoint, not H14's adapted best. All136 ordered HEX pairs
are eligible (`a+b<=15`), sampled uniformly per page; all three images come from
that same page/style. Repeated positions, e.g. `0+b=b` and `a=b`, are retained.
Images are selected before encoding, so V3 actually receives3-fragment samples.

The user requested matched images per update:170 triplets =510 image slots
versus H14's32 pages x16 =512. Drop the incomplete training batch. This matches
image slots, not independent images (triplet repeats reduce uniqueness), page
count, symbol marginal distribution or V3 MPD statistics. Do not call it a
random3-fragment ablation or claim that only style exposure changed.

- [Structure1](../../configs/hex_rank2_v3only_ood_triplet_structure1_10k.yaml):
  `recon + content + style + sample + fragment + .1 * commitment`.
- [Structure0](../../configs/hex_rank2_v3only_ood_triplet_structure0_10k.yaml):
  `recon + .1 * commitment`; raw structure terms still monitored.

The two configs differ only in name and structure weight. Both use fragment
decoder style, AdamW LR1e-4/WD.01, relativity15, frozen full VQ state, trainable
encoder/style/decoder and OOD BN, no rank loss, no replay and no teacher.
Train10k, evaluate250, render1000 plus baseline/best/final, as in H14.
Private matched training RNGs keep page/triplet order identical across arms.

Each evaluation reuses one deterministic triple per capped OOD-val page,
seed7701;128 pages give128 triples. The exact crops are saved in
`validation_triplets.json`. Best uses the arm's active validation objective.
Recognition, mappings, source semantic health and reconstruction figures retain
full balanced pages, with complete isolated test at initial/best/final.
Original-weight full-page OOD/source losses are separately monitored, never
used to select a triplet checkpoint.

Compare both selected and final checkpoints, and matched-step trajectories:
structure1 vs H14 fragment measures the total triplet-input intervention;
structure0 vs structure1 isolates the structure term under that intervention.
Primary outcomes are OOD content recognition/color error and old-domain
recognition/color retention, with Hungarian/MLCCR16/active-code diagnostics.
Require exact unchanged VQ and finite losses, but do not infer improvement
from a lower total loss after deleting its structure terms. No automatic
extension or hyperparameter adjustment is registered. The proposed H14 mixed
source-page experiment remains a separate, unlaunched direction.

Submitted2026-10-21: job241186,
`20261021-1009__hex_rank2_v3only_ood_triplet_struct1_bs170_s0_10k`, and job241187,
`20261021-1009__hex_rank2_v3only_ood_triplet_struct0_bs170_s0_10k`.
Both actual-size10-step CUDA smokes and108 unit tests passed before submission.

Early formal observation, not acceptance: at step500, structure1 OOD/source-val
recognition is `.199707/.190918` with4 active codes; structure0 is `.996582/.961426`
with16 codes. Both VQ states remain unchanged. The input/weight comparison is
intact (step1 raw structure identical at1.84010; only its weight differs).
Keep the registered10k budget unchanged and report any collapse as this
structure-weight/data-composition result, not a universal failure of V3 structure.

### H15 Acceptance (2026-10-21)

Both jobs completed10k, with selected/final checkpoints and no VQ-state drift.
All42 expected rows per run are present, with finite losses and constant170
samples/510 images. A compute-node audit compared every VQ parameter/buffer in
both best/latest checkpoints to the original epoch59 state: all exactly equal.
Best selection uses each arm's label-free validation objective, not recognition.
Full-test current-source-map recognition (initial OOD `.850647`, seen `.999988`):

| Arm | Selected step | OOD best / final | Seen best / final | OOD active codes best / final |
|---|---:|---|---|---|
| Structure1 | 7250 | `.184906 / .187500` | `.187500 / .187438` | 3 / 3 |
| Structure0 | 9500 | `.999908 / 1.000000` | `.990363 / .993769` | 16 / 16 |

Evidence: each run's `adaptation_summary.json`, `best_1_evaluation.json`,
`metrics.jsonl` and `vis/*visuals*.json`; lightweight configs/metrics/summaries
are retained under [key runs](../../experiment_records/key_runs/).
Structure0 final source MLCCR16=1 and assignment agreement `.990234` on the
fixed source-val pages. Structure1 final MLCCR16 is `.1875`; collapse is in
encoder assignments, not frozen atom vectors. It begins by step250 (4 codes).

At step1, both arms have raw structure1.84010 versus reconstruction `.09977`.
Full pages cover all16 symbols, while arithmetic triples have uneven content
composition and repeated positions. Their sample-mean content variability
therefore includes content identity, not just unwanted style. The original
ratio15 structure constraints may conflict with preserving these embeddings.
This is a plausible mechanism, not an isolated proof: only structure weight1
on this specific3-fragment dataset is rejected, not all V3 structure objectives.

Structure0 improves complete-page OOD-val reconstruction `.131323 -> .006045`
at best (`.006223` final). The fixed128-fragment visual sample's OOD foreground
chroma RMSE improves `.174217 -> .034632/.034523` (best/final); inspected best
images recover the new colors and glyphs. However source-val reconstruction
worsens `.051199 -> .128840/.128907`; source visual chroma RMSE worsens
`.125957 -> .203812/.206691`. Old-color forgetting remains despite high source
recognition. These color numbers are fixed diagnostic samples, not full-test
color estimates. Do not claim arithmetic-specific adaptation: no operator exists.

### H16 Independent-color Triplet Control (2026-10-21)

User-requested follow-up to H15 structure0: independently sample each `a/b/c`
image's page from existing `HexDigitsV2OODColors/adapt`. All136 ordered HEX
relations remain eligible and uniform. These are random mixtures of the eight
OOD colors, NOT a new continuous RGB palette. Draws are independent, so styles
may coincide; even repeated labels need not use identical images.

Config: [random-triplet structure0](../../configs/hex_rank2_v3only_ood_randomtriplet_structure0_10k.yaml).
Only `finetune_input_mode` and run name differ from H15 structure0. Start fresh
from original RANK2 epoch59, not the adapted best. Batch170/drop-last (510 image
slots), AdamW1e-4/WD.01,10k, fragment style, trainable encoder/style/decoder+BN,
exact frozen VQ, recon1+native commit.1, no structure/rank/replay/operator.

Hypothesis: successful reconstruction-driven adaptation need not depend on
triplet members sharing style. Compare best/final OOD recognition/color and
source recognition/color with H15 structure0, keeping original full-page
evaluation and current mappings. Uniform page sampling is uniform over styles
because adapt has256 pages per OOD color. Epoch length remains2048 samples;
only full170-sample batches train. Draw sequences differ between input modes.

Validation uses128 deterministic mixed-style triples, seed7701, with separate
paths/crop positions saved per image; it uses the same capped OOD-val page pool
as H15 but different crops. Best is selected by that arm's active objective.
Use common full-page diagnostics, not different validation crop sets alone,
to compare modes. Eval250, visualization1000 plus baseline/best/final; source
health and all raw/weighted loss plots remain. Mixed-style structure statistics
are descriptive only; applying their original shared-style loss is prohibited.

Submitted as job241768:
`20261021-1730__hex_rank2_v3only_ood_randomtriplet_struct0_bs170_s0_10k`.
Static compilation,110 unit tests and actual-batch10-step CUDA smoke passed in
SLURM job241766. Smoke verifies finite losses, encoder/decoder+BN updates,
all VQ tensors exactly unchanged, no teacher, and baseline/periodic/best visuals.
The real4-worker loader audit confirms2048 sample draws/traversal,12 complete
170-sample batches, and165/170 mixed-style triples in its inspected batch.
The formal validation manifest has128 samples,124 with mixed colors. Palette
audit confirms256 adapt /64 val /256 test pages per OOD color; no seen styles
enter optimization. Same-color coincidences are expected, not a sampling bug.
Formal baseline and step1 completed: train loss `.107768`, val loss `.125372`,
OOD/source-val recognition `.864746/1.0`, zero VQ drift. These are startup
checks, not an adaptation outcome. Temporary smoke artifacts are removed;
`runs/smoke_20261021_randomtriplets_retry.log` retains the test evidence.

### H16 Acceptance (2026-10-22)

Job241768 completed10k with42 expected metric rows, finite losses and constant
170-triplet/510-image batches. Loss-selected best is step9750, not a checkpoint
reselected by recognition. Full OOD/seen tests use32768/160000 fragments and
refreshed source-majority mappings:

| State | OOD recognition | Seen recognition | OOD active codes |
|---|---:|---:|---:|
| Initial | .850647 | .999988 | 16 |
| Best9750 | .999878 | .987294 | 16 |
| Final10000 | .999969 | .992294 | 16 |

Final has only1 OOD error. Current and initial-fixed mapping recognition agree;
source majority identities and MLCCR16 remain1, with full VQ tensors exactly
unchanged at best/final. Thus high recognition is not a remapping artifact.
Selected/final complete-page OOD-val reconstruction is `.006057/.006018`,
versus initial `.131323`; source-val reconstruction rises from `.051199` to
`.120741/.121268`. On the fixed8-page visual sample, OOD chroma RMSE improves
`.174217 -> .034227/.034761`, but source chroma worsens
`.125957 -> .215509/.212675`. The inspected OOD best grid restores colors/glyphs;
old-color forgetting persists, despite good source content recognition.

H15 same-style structure0 gives best/final OOD `.999908/1.0`, source
`.990363/.993769`, and OOD visual chroma `.034632/.034523`. H16 is near-identical
in OOD quality, without a clear source-retention advantage. At seed0, shared
style within the triplet is not necessary for structure-free reconstruction
adaptation. This is not statistical equivalence or a claim about applying V3
structure to mixed styles. No extension or new training job is submitted.

### Why Fine-tuning Beats The Earlier Recipe (2026-10-22)

Evidence: [saved-artifact audit](../../experiment_records/posthoc/20261022_finetune_comparison/audit.json),
[comparison CSV](../../experiment_records/posthoc/20261022_finetune_comparison/comparison.csv),
and [reproducible audit](../../scripts/audit_hex_finetune_comparison.py).
SLURM242848 checks9 runs' selected/final checkpoints, BN buffers, exact VQ
equality, metric schedules and shared source SHA256. It performs no model
forward, parameter update, recalibration or test-based checkpoint selection.
The preceding audit attempt242844 stopped on a legacy-config missing default;
the corrected reader handles historical page-mode configs and completed.

The closest no-replay comparison is H13:
`20261019-0754__hex_rank2_codeRecon_adapt_noreplay_addw001_tgw1_recon3_s0_20k`.
It starts from the SAME RANK2 epoch59 checkpoint, same eight OOD colors/splits,
same frozen content VQ, and trainable encoder/style/decoder as H16. Neither
optimizes source replay; H13's saved source loss weight30 is inactive. Source
data still supplies diagnostics/mappings, not optimization. Neither optimizes
OOD structure or rank loss in this comparison.

| Setting | H13 no-replay codeRecon | H16 successful fine-tuning |
|---|---|---|
| OOD BN | Entire V3 eval mode; running moments frozen | V3 train mode; OOD batch statistics and running updates |
| Encoder / decoder LR | `3e-6 / 3e-6` | `1e-4 / 1e-4` |
| Optimizer / weight decay | AdamW /0 | AdamW /.01 |
| OOD reconstruction | Weight3, sampled observed triples | Weight1, all input fragments |
| Arithmetic | Frozen plus, MSE prediction .01 + target .01; target weight1 from step1 | No operator or arithmetic gradient |
| Commitment | Prediction-to-nearest-atom .001; image-encoding commitment discarded | Native image-encoding commitment .1 |
| Encoder OOD input/update | 8 full pages x16 =128 image slots | 170 triples x3 =510 image slots |
| Decoder OOD input/update | 8 triples/page x8 pages x3 =192 slots with repeats | 510 slots; each input reconstructed |
| Style supplied to decoder | Average across each same-style triplet | Per-image style, no averaging |
| Triplet style | Same page/color; repeated positions reuse images | Independently sampled OOD page/color per position |
| Budget | 20k | 10k |
| Best selection | Combined OOD arithmetic + reconstruction objective | Active OOD reconstruction/commitment objective |

H13 optimized objective (target weight1 already absorbed):

```text
3 * L_triplet_recon
  + .01 * MSE(pred_vq, stopgrad(c_vq))
  + .01 * MSE(stopgrad(pred_vq), c_vq)
  + .001 * L_prediction_commit
```

H16: `L_input_recon + .1 * L_image_commit`. These commitment terms constrain
different objects: H13 constrains the plus output, H16 the image encoder's
raw content versus its selected atom. H13 triplet reconstruction DOES pass
style gradients and update decoder parameters; it is not the older frozen-
decoder `ood_self_reconstruction_loss` helper. `model.eval()` freezes BN
statistics, not autograd or trainable affine/decoder weights.

Ranked explanations, with uncertainty preserved:

1. **BN domain policy is a leading candidate.** H13 selected/final encoder and
   decoder BN buffers are tensor-identical to initial (0 counter increments).
   H16 active encoder/decoder BN counters advance10k, and moments change.
   Color shift changes feature statistics; allowing OOD normalization changes
   both optimization and inference behavior. These facts do not quantify BN's
   independent causal contribution. The earlier color-retention audit shows
   BN sensitivity, not that BN alone explains the recognition gap.
2. **Optimization scale and image exposure differ materially.** H16 nominal LR
   is33.3x larger, and uses510 versus128 OOD encoder slots/update. H13 decodes192
   repeated slots drawn from only8 pages. Even20k H13 is not a matched data or
   optimization budget to10k H16. Weight3 on reconstruction is not equivalent
   to multiplying Adam's learning rate by3 or changing its competing gradients.
3. **H16 removes a competing semantic pressure and adds an image commitment
   anchor.** The frozen teacher fits source atoms, but erroneous OOD assignments
   can feed mutually reinforcing arithmetic gradients into a/b and c. H13
   weighted arithmetic increases `.02513 -> .21285` while its weighted recon
   becomes `.21371` by20k. This documents unstable fit, not gradient dominance:
   scalar loss magnitudes are not parameter-gradient norms. A matched
   arithmetic on/off experiment under the strong fine-tuning recipe is missing.
4. **Pooling, grouping and decay are secondary uncontrolled differences.**
   H14 page-mean fine-tuning already reaches `.998840` selected OOD, so removing
   style averaging is not necessary. H15 same-style structure0 reaches1.0 final,
   so mixed colors are not necessary either. Full-page structure1 also works
   well, whereas3-fragment structure1 collapses; do not generalize its failure
   or use it to explain H13, where OOD structure was already disabled.

H13 acceptance: best1000 OOD/seen `.875244/.933613`, final20k
`.196442/.267313`; final validation has6 active codes, MLCCR16 `.25`, source
assignment `.092285`. Both selected/latest full VQ states are unchanged and
teacher drift remains0. OOD visual chroma improves `.127863 -> .110836` between
best/final while recognition collapses: color improvement alone is not success.
Removing replay did not rescue the OLD recipe and also stopped source-driven
BN updates. It is evidence that removing replay alone is insufficient, NOT
evidence that replay cannot oppose adaptation, nor proof arithmetic is solely
responsible. Strong source replay may still preserve old semantics/rendering.

The defensible conclusion is that unrestricted target-domain reconstruction
with suitable optimization/normalization is a much stronger HEX baseline.
Fine-tuning is itself adaptation, not a fundamentally separate task. Its
near-perfect OOD content does not mean it preserves old colors or dominates
every retention objective.

Next proposed causal controls (not launched): from H15 structure0, change ONLY
BN policy to frozen moments in one arm, ONLY LR to3e-6 in another. Preserve
batch size, pooling, loss,10k budget, data and initialization; these estimate
individual contributions conditional on the successful recipe, not interactions.
Then evaluate arithmetic on/off using matched settings. With OOD accuracy near
ceiling, eventual arithmetic benefit should also be tested for sample/step
efficiency or retention, not claimed from an impossible large final-accuracy gain.

### H16 Frozen-Operator OOD Addition Probe (2026-10-22)

User-requested post-hoc evaluation of H16's loss-selected `best_1.pt` (step9750),
paired with the unchanged source RANK2 codeRecon2048x3 teacher (best step12500).
No fine-tuning, BN recalibration or arithmetic retraining is performed.
See [reproducible evaluator](../../scripts/evaluate_finetuned_addition.py),
[lightweight results](../../experiment_records/posthoc/20261022_finetuned_addition/20261021-1730__hex_rank2_v3only_ood_randomtriplet_struct0_bs170_s0_10k/evaluation.json),
and [figures / manifests](../../runs/20261021-1730__hex_rank2_v3only_ood_randomtriplet_struct0_bs170_s0_10k/posthoc_addition_best_1/).

Evaluation uses all136 ordered non-overflow HEX pairs, each with64 test-image
triples (8704 total). Each a/b/c independently draws a page from the balanced
eight-color OOD test split, seed20261022;147 triples happen to have all three
colors equal and8557 have mixed colors. This is independent random color
sampling, not three-distinct-color sampling or the old cyclic-style schedule.
Initial/best reuse the exact same saved image manifest; each recomputes its
source majority mappings on512 balanced-label pages (512 fragments per label).

| Metric | Initial V3 | Fine-tuned best9750 |
|---|---:|---:|
| Current-map addition number accuracy |6530/8704 = .750230|8701/8704 = .999655|
| Exact-code accuracy against observed c |5680/8704 = .652574|8698/8704 = .999311|
| LMCA, current label-majority atom inputs |136/136 =1|136/136 =1|

Number accuracy rises24.9426 percentage points; exact-code rises34.6737.
Current/fixed source-mapping number accuracies coincide. Three number errors
occur, one each among64 samples for decimal pairs `(5,6)`, `(5,8)`, `(5,10)`;
all other133 pairs are perfect on this sampled test. Exact-code also depends
on observed c's encoder output; it is not the same criterion as true sum label.

Full VQ state is identical to source; V3/teacher parameters and buffers remain
unchanged through evaluation. SLURM242915 completed inference;242925 repeats
the deterministic probe with readable figure titles and complete health fields.
The result supports direct reuse of the source arithmetic operator after this
reconstruction-only perceptual adaptation. It does not establish an arithmetic
adaptation benefit, unseen-pair generalization, or perfection on every possible
OOD image combination. Source-color forgetting remains a separate limitation.

### H17: Sixteen Examples Per Color/Symbol (2026-10-23)

Question: how much of H16's OOD perceptual adaptation survives when its training
pool is reduced16-fold? This is a data-budget comparison at a fixed optimizer
budget, not a compute-budget reduction or a new arithmetic objective.

Config: [random triplets,16 pages/style](../../configs/hex_rank2_v3only_ood_randomtriplet_structure0_16ppstyle_10k.yaml).
Formal run: `20261023-1040__hex_rank2_v3only_ood_randomtriplet_struct0_16ppstyle_bs170_s0_10k`,
SLURM243895 on ws-ia, one RTX5000 Ada,32GB/4CPU/24h. CUDA smoke243890 passed
10 steps: encoder/decoder gradients nonzero, VQ exactly frozen,510 images/step,
all128 color/symbol cells contain16 eligible images. Smoke is engineering only.
Control: H16, `20261021-1730__hex_rank2_v3only_ood_randomtriplet_struct0_bs170_s0_10k`.
Both start fresh from RANK2 epoch59, not from H16's adapted best. New pool:
16 deterministic adapt pages per OOD color, seed0,128 pages/2048 fragments.
Each page contains all16 symbols once, so every color/symbol has exactly16
images, versus256 in H16. Original files are neither deleted nor regenerated.

Keep independent color/page draws, batch170/510 images,10k steps, LR1e-4,
AdamW decay.01, reconstruction1/native commitment.1, structure0, train-mode
BN, exact frozen VQ and no teacher/replay/rank penalty. The original2048-draw
traversal length is retained, yielding12 complete batches; eligible images
come ONLY from the128 selected pages. `training_data_manifest.json` records
the subset and data provenance. Validation/test/source mapping pools and
deterministic validation samples are unchanged; best selection remains the
label-free active validation objective.

Acceptance: compare both selected best and final against H16 using complete
OOD test recognition, source content health, active codes/MLCCR, and OOD/source
foreground reconstruction diagnostics. Report the recognition/reconstruction
gap and time-to-adapt; do not select the best checkpoint by test recognition.
Retain baseline, every1000-step and best/final visual bundles; eval every250.
No automatic extension or subset reselection based on test results. If this
seed works well, further data-budget/seed tests remain separate experiments.

### H17 Acceptance (2026-10-24)

Job243895 completed all10k steps. `best_1.pt` and `latest.pt` both correspond
to10000; selection uses the minimum label-free validation objective `.006168`,
not recognition. Read-only SLURM245920 passed the
[saved-artifact audit](../../scripts/audit_finetune_data_budget.py), with
[machine-readable evidence](../../experiment_records/posthoc/20261024_finetune_data_budget/audit.json)
and [comparison table](../../experiment_records/posthoc/20261024_finetune_data_budget/comparison.csv).
No model inference, BN recalibration or training was performed during this audit.

**Evaluation really is matched, not only its directory names.** All recorded
initial/best/final OOD-test and source-test ordered page lists are identical
across H16/H17. OOD test has2048 pages/32768 fragments,256 images per color/symbol;
source test has10000 pages/160000 fragments. Recognition validation uses the
same128 OOD pages/2048 fragments. Deterministic validation-triplet manifests and
effective V3 configs have identical SHA256 hashes, and entire baseline payloads
match. The16-image restriction applies only to the128 selected training pages.
All128 color/symbol cells have16 images; complete adapt/val/test filename sets
are disjoint. The original source checkpoint hash is also identical.

| Measure | H16:256 images/color/symbol | H17:16 images/color/symbol |
|---|---:|---:|
| Eligible training images |32768|2048|
| Label-free selected step |9750|10000|
| Selected OOD-test recognition |.999878 (4 errors)|.999603 (13 errors)|
| Final OOD-test recognition |.999969 (1 error)|.999603 (13 errors)|
| Selected seen-test recognition |.987294|.988494|
| Final seen-test recognition |.992294|.988494|
| Selected full-page OOD-val recon MSE |.006057|.006414|
| Final full-page OOD-val recon MSE |.006018|.006414|
| Selected source-val recon MSE |.120741|.134545|
| Final source-val recon MSE |.121268|.134545|
| Selected eight-page OOD visual foreground chroma RMSE |.034227|.034198|

H17 improves OOD test from initial `.850647` by14.8956 percentage points, while
remaining .0275 points below H16's selected result and .0366 below its final.
All13 H17 errors are pink: nine `5 -> a`, two `1 -> f`, two `f -> 1`; the other
seven colors are perfect on this test. Current/fixed recognition and Hungarian
oracle accuracy coincide. All16 codes remain active, MLCCR16=1, OOD-test usage
perplexity15.99998; best/final full VQ state is tensor-identical to initialization.
All42 metric rows are present (0,1,250,...,10000), losses finite,510 images/update,
weighted components sum to the optimizer objective, and structure weights stay0.

Some early validation points favor H17 (at250: `.998535` versus `.996094`), but
not consistently: first validation1.0 is4250 versus1500 in H16. Both stay1.0
from4250 onward on the2048-fragment recognition validation pool. That rounded,
saturated curve cannot distinguish the remaining full-test errors. OOD recon
grids are visually similar; a negligible chroma advantage on eight displayed
pages is not evidence for better overall reconstruction. Full-page OOD-val MSE
is5.9% higher at selection (6.6% at final); source color forgetting is slightly
worse, with source-val MSE `.051199 -> .134545` and visual chroma `.125957 -> .222076`.

Conclusion: **16 examples/color/symbol already preserve near-ceiling adaptation
at seed0; smaller data is not shown to be better.** Training compute is unchanged:
510 image slots x10k =5.1M presentations in both arms. The smaller pool sees about
16x more reuse per eligible image on average; random triplet recombinations do
not create new independent images. A plausible explanation is that the source
already recognizes85% of these glyphs, and this synthetic shift has only eight
new colors with unchanged character/font structure. This is an interpretation,
not a causal test of why16 examples suffice. One subset/training seed does not
establish a general sample-complexity threshold, nor eliminate old-color forgetting.
If continuing, register lower budgets (e.g.1/4 images per cell) or new subset
seeds, keeping evaluation fixed; do not extend this saturated10k run unchanged.

### H18: Four Examples Per Color/Symbol (2026-10-24)

User-requested next data-budget test, matched to H17/H16. Hypothesis: OOD
reconstruction-only fine-tuning may still preserve strong recognition with just
4 images per color/symbol, or reveal a sample-limited regime hidden at16.
Config: [4 pages/style](../../configs/hex_rank2_v3only_ood_randomtriplet_structure0_4ppstyle_10k.yaml).
The seed0 subset contains32 pages/512 HEX fragments and is nested in H17's128
pages. Initial V3 remains the original RANK2 epoch59, not an adapted checkpoint.

Only the training pool limit changes. Keep random independent image styles,
170 triplets/510 image slots per update,10k steps, LR1e-4/AdamW decay.01,
fragment-style decoding, recon1 + native image commitment.1, train-mode BN and
exact frozen VQ. No arithmetic, replay, structure or rank penalty. Retain the
2048-draw traversal and drop_last, so reducing the pool does not reduce batch
size or total optimizer budget. Validation/test and deterministic validation
triplets are unchanged; eval250, visuals1000 plus baseline/best/final.

Choose best by label-free validation objective. At completion compare best and
final full OOD-test recognition, source recognition/assignment, active codes,
MLCCR and OOD/source reconstruction/color errors with H17 and H16. Report
absolute error counts and per-style failures, not just rounded near-ceiling
curves. A practical retention target is OOD >=99% with all16 codes/MLCCR16=1,
but source forgetting remains separately evaluated. No test-based subset
reselection, new checkpoint criterion, automatic extension, or arithmetic
benefit claim. One seed cannot establish a general minimum data requirement.

Submitted run `20261024-2023__hex_rank2_v3only_ood_randomtriplet_struct0_4ppstyle_bs170_s0_10k`,
SLURM246395, ws-ia RTX5000 Ada x1,32GB/4CPU/24h. Training log is
`runs/<run_name>/train.log`. CUDA smoke246393 passed10 steps and16 focused unit
tests; all32 eligible pages are confirmed members of H17's128-page manifest.
Full170-triplet batches, nonzero encoder/decoder gradients, BN updates, finite
objective/components and tensor-identical VQ states passed. Smoke is engineering
evidence only, not an additional formal result.

### H18 Acceptance (2026-10-24)

Job246395 completed10k. The loss-selected checkpoint is7500, not the most
accurate test checkpoint. Best/final full OOD-test recognition is
`.995270/.998260` (155/57 errors out of32768); seen-test `.982194/.989763`.
Initial OOD is `.850647`. Both checkpoints retain16 active codes, MLCCR16=1
and exactly unchanged VQ state. Current source, fixed source and OOD Hungarian
recognition agree; source majority atom identities are unchanged.

The [matched artifact audit](../../experiment_records/posthoc/20261024_finetune_4ppstyle_acceptance/audit.json)
confirms identical baseline, evaluation page lists and validation triplets across
256/16/4-image budgets, nested training pools,42 metric rows, finite components,
correct weighted sums and510 image slots/update. At selection,4 images/cell is
.4333 percentage points below16 images/cell; final is .1343 points lower.
The selected OOD full-page validation recon MSE rises from H17 `.006414` to
`.010069` (final `.009974`); eight-page visual chroma RMSE rises from `.034198`
to `.043756` (final `.043271`). Source reconstruction remains poor: selected/
final MSE `.137819/.134841` versus initial `.051199`. Near-ceiling recognition
therefore hides measurable sample-budget sensitivity, not literally identical
performance. Final errors are53 pink plus4 cyan; the other six colors are perfect.

User-requested implementation audit: read-only GPU job246463 reruns initial,
best and final on all32768 OOD test fragments. Exact correct counts, confusion,
per-page records and validation objectives reproduce. See the
[integrity results](../../experiment_records/posthoc/20261024_finetune_eval_integrity/audit.json)
and [reproducible auditor](../../scripts/audit_finetune_eval_integrity.py).
Encoder/VQ/decoder hooks verify all evaluation forwards run under no_grad and
eval mode, including source mapping, recognition, loss, assignment and visuals.
The surrounding audit leaves global gradients enabled and model parameters
trainable, so it does not hide a missing evaluation guard. All parameters,
buffers (including BN/VQ), and a sentinel preexisting gradient are bitwise
unchanged; backward and optimizer-step calls are forbidden during evaluation.
Manual counts from captured VQ indices and filename labels reproduce metrics.
Rotating the source mapping yields0 accuracy; constant images yield1/16.
Recognition does not substitute the locally fitted OOD oracle mapping.

The actual training loader only draws from the32 declared pages. Decoded RGB
hashes show512 unique selected fragments and zero selected-page/fragment
overlap with complete val/test; val/test also have no exact pixel overlap.
This rules out exact copying, not template similarity: synthetic glyphs share
a font by design.18 focused tests now include eval no-grad/BN invariance and
the distinction between supplied-map recognition and local Hungarian oracle.
No training algorithm or evaluation metric fix was needed. The auditor uses
the original setup_seed/CuDNN settings for numerical loss reproducibility.

The task is known-character adaptation, not learning new character categories.
The generator shares one font and fixed nominal glyph size with source, with
small jitter/translation, noise and blur; target splits reuse the same eight
new colors. Every one of the128 color/character combinations is represented in
the training subset. Also,512 eligible images receive5.1M image presentations
over10k updates, about9961 average repetitions/image. These properties make
high accuracy plausible, but are not a measured causal decomposition of the
gain. Current-domain test correctness is not evidence of generalization to
unseen character classes, fonts or colors beyond this target palette.

### H19: One Example Per Color/Symbol (2026-10-24)

User-requested conditional next experiment: launch only after the H18 code/data
integrity audit finds no validity issue. Config:
[one page/style](../../configs/hex_rank2_v3only_ood_randomtriplet_structure0_1ppstyle_10k.yaml).
Use a nested seed0 subset of H18:8 pages,128 distinct fragments, exactly1 per
color/symbol. Start fresh from original RANK2 epoch59. All other settings match
H18: random independent styles, fragment decoding, recon1+native commitment.1,
structure/replay/arithmetic/rank off, frozen VQ, train-mode BN, LR1e-4,
batch170/drop-last,10k steps, eval250/visual1000 and unchanged validation/test.

Question: does reducing coverage to one image per style/character expose a
sample-limited regime? Compare selected/final full-test recognition, actual
error counts, source health, code usage and reconstruction with H16-H18.
Select best by the same label-free validation objective; no test-based subset
reselection or early stopping. No automatic extension. Original H18 practical
retention target (OOD >=99%,16 codes/MLCCR16=1) remains diagnostic.

Terminology: call this **one-example-per-style/class unsupervised adaptation**,
not an unqualified16-way1-shot novel-class classification result. All16 classes
were pretrained; across eight colors there are still eight target images per
class, and extra unlabeled validation images select the checkpoint. Classical
[Matching Networks](https://arxiv.org/abs/1606.04080) instead evaluates learning
new classes from a small labeled support set. Repeating a fixed sample in SGD
does not increase its distinct-image count, but128 training images plus5.1M
presentations is not "128 images seen once". Preserve this qualification in
future reporting even if H19 succeeds.

Launched `20261024-2136__hex_rank2_v3only_ood_randomtriplet_struct0_1ppstyle_bs170_s0_10k`,
SLURM246467, ws-ia RTX5000 Ada x1,32GB/4CPU/24h. Audit and10-step CUDA smoke246463
passed before submission;18 unit tests passed in a separate CPU allocation.
The smoke verifies8 selected pages/128 images,1 image in every color/symbol
cell, full170-triplet batches and exactly frozen VQ; its page list is a subset
of H18's. Smoke metrics are not scientific results.

### H19 Acceptance (2026-10-24)

Job246467 completed10000 steps. The label-free validation objective selects
`best_1.pt` at step500; `latest.pt` is step10000. This is the earliest selected
checkpoint in the matched data-budget series, not the maximum-recognition
checkpoint. All four runs start from the same initial OOD-test recognition
`.850647` (27874/32768).

| Images per color/symbol | Eligible images | Selected step | Selected OOD-test | Final OOD-test | Selected seen-test | Final seen-test |
|---|---|---|---|---|---|---|
|256 (H16)|32768|9750|.999878 (4 errors)|.999969 (1 error)|.987294|.992294|
|16 (H17)|2048|10000|.999603 (13 errors)|.999603 (13 errors)|.988494|.988494|
|4 (H18)|512|7500|.995270 (155 errors)|.998260 (57 errors)|.982194|.989763|
|1 (H19)|128|500|.971588 (931 errors)|.979340 (677 errors)|.986969|.972375|

SLURM read-only artifact audit246532 verifies identical ordered test/validation
page lists, validation triplets, source checkpoint and effective V3 config;
balanced nested training subsets; disjoint split filenames; finite losses and
the expected42 metric rows. Both saved checkpoints retain all VQ state tensors
exactly. The complete OOD test remains2048 pages/32768 fragments,256 per
color/symbol, and seen test remains10000 pages/160000 fragments. Current,
initial-fixed and Hungarian recognition agree for H19; source majority atom
identities remain unchanged. This audit reads saved artifacts, not a new GPU
forward; the prior H18 runtime no-grad/BN/state audit remains separate.
Evidence: [artifact audit](../../experiment_records/posthoc/20261024_finetune_1ppstyle_acceptance/audit.json)
and [comparison CSV](../../experiment_records/posthoc/20261024_finetune_1ppstyle_acceptance/comparison.csv).

**Interpretation.** One image/cell still improves final OOD by12.87 percentage
points over zero-shot, but loses1.89 points versus four images/cell (selected:
2.37 points lower). It misses the registered practical99% OOD target without
collapsing:16 active codes, MLCCR16=1, final OOD perplexity15.99 and zero VQ
drift. This is the first clear sample-limited regime in this nested seed0
series, not evidence that smaller data improves adaptation.

Errors are strongly style-specific. Final pink accuracy is3464/4096=.845703;
its632 errors account for93.35% of all677 errors. The other seven colors
jointly reach28627/28672=.998431. Cyan has39 errors, gold5, peru1, and the
remaining four colors none. The largest overall confusion pairs are4->2
(192),5->a (140),3->5 (114),a->6 (71),9->4 (57); these counts aggregate styles,
not a measured style-by-pair decomposition.

There is reconstruction overfitting, but recognition and reconstruction do
not move identically. From selected500 to final10000, train objective falls
`.010523 -> .001725`, while validation objective rises `.015227 -> .022565`.
Full-page OOD-val recon MSE rises `.015636 -> .021221` (four-image control:
`.010069 -> .009974`). Source-test recognition falls `.986969 -> .972375`,
and source-val recon MSE rises `.109973 -> .133132`; old-color forgetting is
still present. Meanwhile OOD recognition improves `.971588 -> .979340`.
Do not redefine best by test accuracy or describe every metric as degrading.
The fixed eight-page visual sample also has slightly better foreground color
error at final, despite worse full-page MSE.

Decision: accept as a healthy but below-target one-example-per-style/class
adaptation result. No unchanged extension or new job is submitted. A useful
next experiment would replicate training-subset seeds and/or compare matched
arithmetic on/off in the1- or4-image regime, retaining the successful BN/LR
recipe, source-health monitoring and label-free checkpoint selection. That
is a proposal, not evidence of an arithmetic benefit; a single nested subset
does not establish the average data-scaling curve.

### H20: One-Image Subset Seed Control (2026-10-25)

User requests another seed after H19's pink-specific failure. Hypothesis:
the selected one-page-per-color training subset contributes to that failure,
rather than pink necessarily being intrinsically difficult. Use
[subset1 config](../../configs/hex_rank2_v3only_ood_randomtriplet_structure0_1ppstyle_subset1_10k.yaml).
Only change `finetune_subset_seed: 0 -> 1` and the run name. Keep training
`seed: 0`, validation-triplet seed7701, all validation/test pools, the original
RANK2 epoch59 initialization, LR1e-4, batch170,10k steps and all losses fixed.
No arithmetic, replay or structure; frozen VQ, trainable encoder/decoder/BN.
This isolates training-subset selection, not optimization-seed sensitivity.
Selection remains one page per color/128 total images without resampling based
on any validation/test result. All eight colors are resampled, not pink alone.

At acceptance compare both label-free-selected best and final with H19:
overall OOD `.971588/.979340`, pink `.810547/.845703`, seen `.986969/.972375`,
reconstruction losses, code usage/MLCCR and source-color retention. Inspect
per-style error counts, not only overall accuracy. The practical99% OOD target
and16 active codes/MLCCR16=1 remain diagnostics; checkpoint selection uses
only the same label-free validation objective. A large seed difference would
support sample sensitivity but two subsets would not estimate its variance
reliably or prove that a particular pink image is the sole cause. No automatic
extension, seed search or test-based run selection.

Launched `20261025-1000__hex_rank2_v3only_ood_randomtriplet_struct0_1ppstyle_sub1_bs170_s0_10k`,
SLURM246905, ws-ia RTX5000 Ada x1,32GB/4CPU/24h. Preflight246904 confirms
only subset seed/run name differ, all eight selected pages change,128 balanced
images remain, and no selected filename overlaps validation/test. Pink changes
from `8f0d6b92e14c375a_pink.png` to `b4f03927d1ae5c68_pink.png`.
The18 focused tests pass inside that CPU allocation. No training-code changes
were needed; this is a config-only resampling control using the previously
CUDA-validated one-image pipeline.

### H20 Acceptance (2026-10-25)

Job246905 completed10000 steps, including full best/final test evaluation and
visuals. Both subset seeds select `best_1.pt` at step500 by the label-free
validation objective, not recognition. Training seed stays0; all eight
training pages change with subset seed1. This is a subset-selection control,
not a replication across optimization seeds.

| Subset seed/state | Step | OOD-test current | Pink current | Seen-test current | OOD errors |
|---|---|---|---|---|---|
|0 best|500|.971588|.810547|.986969|931|
|1 best|500|.990814|.948730|.937238|301|
|0 final|10000|.979340|.845703|.972375|677|
|1 final|10000|.950165|.929932|.927256|1633|

SLURM artifact audit246929 checks the same source checkpoint, baseline,
ordered validation/test page lists and validation triplets;128 balanced
training images per run;42 expected metric rows; finite losses/weighted sums;
510 images per update; correctly selected best; and all four VQ tensors
exactly equal to the initial checkpoint at best/final. Full OOD test remains
32768 images/256 per color-symbol, seen test160000 images. This is read-only
saved-artifact verification, not another training or inference experiment.
Evidence: [audit](../../experiment_records/posthoc/20261025_finetune_subset_seed_acceptance/audit.json),
[comparison](../../experiment_records/posthoc/20261025_finetune_subset_seed_acceptance/comparison.csv),
[per-style counts](../../experiment_records/posthoc/20261025_finetune_subset_seed_acceptance/per_style.csv).
Reusable audit: `scripts/audit_finetune_subset_seeds.py`, SLURM-only.

**Subset sensitivity is supported, overall superiority is not.** At selection,
seed1 improves OOD by1.92 points and pink by13.82 points versus seed0, clearing
the practical99% OOD target. But seen recognition is4.97 points worse already
at step500. At final, pink remains8.42 points better while total OOD is2.92
points worse and seen is4.51 points worse. Thus the original pink result is
not an invariant property of that style, but changing all eight training pages
does not identify the pink image alone as the causal factor. Two subsets do
not estimate seed variance reliably. Do not select whichever seed gives the
best test result for the headline claim.

**Late failure changes from style-specific to symbol-specific.** Seed1's final
1633 errors include1123 cases of5->a and478 ofa->5:1601/1633=98.04%. Errors
spread across all colors; pink contributes287, versus632 for seed0. The first
observed source-majority remap is step2500. At final, code13 changes5->a and
code14 changesa->5; the other14 code identities stay unchanged. VQ vectors
never move, but the encoder's assignments do. Final current-source and local
Hungarian OOD recognition both equal `.950165`, whereas fixed-initial-map
recognition is `.923004`. Even remapping cannot recover best `.990814`, so
this is semantic confusion as well as identity drift, not merely numbering.
Seen current/fixed recognition is `.927256/.890231`.

Best/final retain16 active codes; final OOD perplexity is15.899. MLCCR16 is1
at both endpoints but temporarily falls to15/16, and final source assignment
agreement is `.896484` versus seed0 `.969238`. No global few-code collapse,
but neither16 active codes nor final MLCCR1 guarantees preservation of the
original symbol identities or high per-image accuracy.

Overfitting persists: train objective `.010288 -> .002772`, validation
objective `.016009 -> .023176`, full-page OOD-val recon MSE
`.016153 -> .023912`, and source-val recon MSE `.121163 -> .144553`
from500 to10000. Inspected best/final OOD grids show new colors are rendered,
but later5/a glyph errors grow; this is not the old all-brown rendering issue.

Decision: accept as evidence of training-subset sensitivity with an early
OOD gain and worse source retention/late stability. Keep both best and final
in comparisons; no unchanged extension or new formal run is submitted. If
arithmetic is reintroduced, a useful matched target is preventing5/a confusion
and identity drift while retaining OOD rendering, not merely exceeding an
already99% early peak. An old frozen operator cannot be assumed compatible
with remapped codes; check current LMCA/image addition first. This remains
a proposed arithmetic hypothesis, not evidence that arithmetic solves it.

### H21: Frozen Arithmetic Added To Matched One-Image Fine-tuning (2026-10-25)

User requests adding a frozen operator to both one-image subset seeds. Start
both fresh from RANK2 epoch59, not the adapted best500/final checkpoints.
Controls are H19/subset0 and H20/subset1. Only add a frozen codeRecon operator
and its arithmetic gradient to the successful fine-tuning loop; preserve
LR1e-4, AdamW decay.01, trainable encoder/style/decoder/BN, frozen VQ, image
recon1+native commit.1, batch170/drop-last,10k steps, subset-specific128 images,
training seed0, validation seed7701, eval250 and visual1000. No replay,
structure, L1, predicted-image reconstruction or prediction commitment loss.

Teacher: `20261008-2208__hex_k16_mean_rank2_codeRecon_h2048x3_bs64_s0_20k/best_1.pt`,
step12500, frozen2048x3 content MLP, matching the exact source V3. Selected
source image number/exact/LMCA were1.0. Preserve torch RNG while constructing
the teacher so loading it cannot alter the matched training order.

Configurations:
[subset0](../../configs/hex_rank2_finetune_codeRecon_1ppstyle_sub0_addw0049_10k.yaml),
[subset1](../../configs/hex_rank2_finetune_codeRecon_1ppstyle_sub1_addw0049_10k.yaml).
`src.finetune_v3` uses the explicit `v3_frozen_operator_ood` mode; it does not
revert to old AGUSA normalization/LR. One image forward supplies reconstruction
and all three arithmetic codes:

```text
pred = STE_VQ(frozen_plus(e_a, e_b))
L = L_recon + 0.1 L_image_commit
    + .0049 MSE(pred, stopgrad(e_c))
    + .0049 MSE(stopgrad(pred), e_c)
```

Both a/b and c encoder paths receive gradients; decoder/style get their
existing self-reconstruction gradients. Teacher and VQ weights/EMA never move.
Scalar directional losses are equal, but gradients are separated: this is not
double-strength gradient on either branch. Numeric metadata only selects
observed image triples or provides evaluation diagnostics, never loss labels.

Weight calibration246938 uses8 training-only batches per subset, no optimizer
steps and no evaluation labels. Choose a shared weight as the smaller of.01
and both `.1 * median(V3 encoder norm) / median(raw arithmetic encoder norm)`,
rounded down to two significant digits. Result `.0049`, initial weighted norm
ratios `.09841/.09843`. This sets a conservative initial scale, not a hard cap
on every batch or later steps. Record:
[calibration](../../experiment_records/posthoc/20261025_finetune_arithmetic_preflight/calibration.json).
Directional gradient isolation, no decoder arithmetic gradient and exactly
frozen teacher/VQ pass on these CUDA batches;18 existing plus6 new focused
tests pass. Smoke/calibration are engineering checks only.

Keep **the same V3-only validation selector** as H19/H20; report combined
validation objective separately. All current source mappings refresh each
eval. Monitor OOD current/fixed/oracle recognition, source retention/assignment,
MLCCR, current LMCA over all136 pairs, image addition accuracy on the unchanged
128 validation triples, raw/weighted losses, encoder gradient ratios and frozen
state drift. Full test remains initial/best/final only. Addition example grids
use same-style visualization pages; training and metric triplets use random
styles. Keep the original reconstruction and source-health figures.

Hypothesis: matched arithmetic improves late symbol stability, especially the
H20 5/a confusion, without damaging early adaptation or source retention.
Primary diagnostic target: at10k, OOD exceeds its matched control by at least
1 point, seen is no more than1 point worse,16 codes remain active, no teacher/VQ
drift and source majority identities are retained. Also report loss-selected
best and style-specific effects; do not replace the fixed-step comparison with
a favorable test-selected checkpoint. Arithmetic-free baselines are H19/H20,
not old frozen-BN AGUSA runs. Two subset seeds with one training seed support
only a controlled pilot, not a general significance claim. No automatic
extension or test-driven weight tuning; decreasing loss alone is not success.

Launched two formal jobs after CUDA smoke246939 passes10 steps per subset and
the complete121-test suite/static checks pass inside SLURM:

| Subset seed | Job | Run |
|---|---|---|
|0|246943|`20261025-1110__hex_rank2_finetune_codeRecon_1ppstyle_sub0_addw0049_s0_10k`|
|1|246944|`20261025-1110__hex_rank2_finetune_codeRecon_1ppstyle_sub1_addw0049_s0_10k`|

Each requests ws-ia RTX5000 Ada x1,32GB RAM/4CPU/24h. Both smoke checkpoints
contain exactly unchanged teacher and VQ state, encoder/decoder gradients are
nonzero, gradient boundaries are isolated, all losses finite, and baseline/
periodic/best/final visual bundles include arithmetic and reconstruction.
Smoke LMCA is1.0 over all136 pairs. These checks validate implementation only.

### H21 Acceptance (2026-10-25)

Jobs246943/246944 both completed10000 steps. Read-only GPU audit247023 passes
on all eight best/final checkpoints (two subsets, with/without arithmetic).
The paired training-image manifests, validation triplets, effective V3 config,
baseline and initial V3 batch loss match exactly. Full test page lists match:
32768 OOD fragments and160000 seen fragments. Current source mappings are
recomputed. All42 metric rows are present; losses are finite, each update uses
510 images, and weighted components sum to the optimizer objective. Full VQ
state and teacher tensors are exactly unchanged at best/final; logged gradients
and drift are zero. Re-evaluation changes no model/BN state and creates no
gradients. Records: [audit](../../experiment_records/posthoc/20261025_finetune_arithmetic_acceptance/audit.json),
[comparison](../../experiment_records/posthoc/20261025_finetune_arithmetic_acceptance/comparison.csv),
[protocol](../../experiment_records/posthoc/20261025_finetune_arithmetic_acceptance/README.md).

Both treatments and both controls select step500 by the unchanged **V3-only
validation objective**, not recognition or the combined arithmetic objective.
Recognition below uses current source mapping and the full held-out test.

| Subset | Arm | Best OOD | Final OOD | Best seen | Final seen |
|---|---|---|---|---|---|
|0|H19 control|.971588|.979340|.986969|.972375|
|0|H21 frozen arithmetic|.990906|.994324|.975638|.979469|
|1|H20 control|.990814|.950165|.937238|.927256|
|1|H21 frozen arithmetic|.992523|.993591|.922231|.937569|

**Both pass the registered fixed10k pilot gate**: OOD gains are+1.498/+4.343
points, seen gains are+.709/+1.031 points,16 codes remain active, source
code-majority identities are retained, and teacher/VQ drift is exactly zero.
Conditional paired style-stratified test-page bootstrap95% CIs for OOD gains
are[1.361,1.624] and[4.160,4.514] points (2000 resamples). These quantify test
sampling uncertainty for the fitted checkpoints, NOT variation across training
seeds. Both experiments still use optimization seed0 and two subset seeds.

Best-checkpoint gains are less uniformly favorable: OOD improves+1.932/+.171
points, but seen drops1.133/1.501 points. The early source-retention cost means
the broad hypothesis of improvement without any early harm is only partial,
despite passing the registered final-step gate. Do not select final based on
test recognition or hide the selected-checkpoint tradeoff.

The strongest symbol-stability evidence is subset1: final5->a/a->5 errors
fall from1123+478=1601 to28+12=40. Unlike H20, source code13/14 do not exchange
majority identities; code->majority-label agreement is1 at every logged eval.
Final source assignment agreement improves `.896484 -> .950195` (subset0:
`.969238 -> .977539`). Final pink recognition improves `.845703 -> .969971`
for subset0 and `.929932 -> .966797` for subset1. Remaining subset1 errors
include f->1 (120) and a->6 (38), so arithmetic does not remove every confusion.

The read-only audit also evaluates the SAME128 random-style validation triples
(86 unique ordered pairs) for all controls and treatments. This is a sampled
validation diagnostic, not exhaustive OOD test addition. LMCA uses all136
ordered canonical pairs with each checkpoint's current source mapping.

| Subset | Arm/state | Addition number | Exact code | LMCA |
|---|---|---|---|---|
|0|Control best/final|.976563 / .984375|.960938 / .968750|1 / 1|
|0|Arithmetic best/final|1 / 1|1 / .992188|1 / 1|
|1|Control best/final|.992188 / .796875|.968750 / .828125|1 / .742647|
|1|Arithmetic best/final|.984375 / 1|.976563 / .992188|1 / 1|

Subset1 control final LMCA is101/136 versus136/136 with arithmetic. This is
consistent with preserving compatibility between visual symbols and the frozen
operator. However, treatment LMCA briefly dips to117/136 at1250/2250/3000/4000,
and MLCCR16 reaches15/16 before recovery. Code-majority identity retention does
not imply label-majority assignments or per-image recognition never fluctuate.
The initial10% gradient calibration is not a dynamic cap: maximum logged
arithmetic/V3 encoder-norm ratios are.3793/.1397 for subsets0/1.

Rendering/overfitting remain separate issues. Subset0 final full-page OOD-val
recon MSE is `.021221 -> .021271` (essentially unchanged/slightly worse), despite
better recognition. Subset1 improves `.023912 -> .021107`. Both treatments'
validation objectives worsen after best500. Final source recon is `.132257`
and `.143158`, still far worse than initial `.051199`; old-color forgetting
is not solved. Inspected subset1 final OOD grid preserves new colors and the
5/a glyphs; curves show stable late recognition rather than late collapse.

Decision: this is **positive matched pilot evidence for the incremental effect
of a frozen arithmetic gradient** under the successful HEX fine-tuning recipe
at one image/cell. It does not invalidate historical C128/frozen-BN negatives,
establish the independent value of c gradients, or show that algebra beats any
generic frozen prior. Next priority is paired arithmetic on/off with independent
optimization seeds, preserving subset manifests and weight.0049; only then
consider a corrupted-operator control to test constraint specificity. No new
formal task, weight search, or unchanged continuation is submitted at acceptance.

### H22 Lower Arithmetic Dose (2026-10-25)

User-requested follow-up to H21 / report R10-R11. Test whether reducing the
arithmetic coefficient from0.0049 to0.0005 preserves OOD gains while reducing
the **best-checkpoint** old-style recognition cost. H21 final old recognition
actually improved in both subsets; do not generalize the early tradeoff to all
checkpoints. Two matched arms retain subset seeds0/1 and optimization seed0.

Configs: [subset0](../../configs/hex_rank2_finetune_codeRecon_1ppstyle_sub0_addw0005_10k.yaml),
[subset1](../../configs/hex_rank2_finetune_codeRecon_1ppstyle_sub1_addw0005_10k.yaml).
Only run name and `plus_loss_weight` change. Both directions stay enabled at
target weight1; both effective coefficients are0.0005. No fresh calibration or
test-driven adjustment. Frozen plus and VQ, trainable encoder/style/decoder/BN,
LR1e-4, decay0.01, reconstruction1, commitment0.1, structure0, batch170,10k steps.
Start from original RANK2 epoch59 and the exact same codeRecon best12500, never
resume an adapted checkpoint. Training-image manifests and validation triples
must match their corresponding H21 arms exactly.

Compare selected best AND final against H19/H20 no-arithmetic and H21 stronger
arithmetic. Inspect OOD/old recognition, per-style errors, source assignment,
LMCA/MLCCR, arithmetic/V3 encoder gradient ratio, and rendering separately.
The initial gradient ratio is expected to be about1%, not constrained thereafter.
Keep the unchanged V3-only validation selector, not the combined arithmetic loss
or accuracy. No automatic continuation or post-test weight changes.

### H23 BN Versus Optimization Scale (2026-10-25)

User-requested causal controls based on H16 / report R05:
`20261021-1730__hex_rank2_v3only_ood_randomtriplet_struct0_bs170_s0_10k`.
Both use all256 images per color/symbol (32768 distinct training fragments),
mixed-style triplets, batch170/510 image slots, structure0, no arithmetic,
no replay, fixed VQ, trainable encoder/style/decoder, and10k steps from epoch59.

| Arm | BN running statistics | LR encoder/decoder | AdamW decay | Recon weight | Image commitment |
|---|---|---|---|---|---|
|H16 reference|update|1e-4|.01|1|.1|
|[BN-fixed](../../configs/hex_rank2_v3only_ood_randomtriplet_structure0_bnfixed_10k.yaml)|source fixed|1e-4|.01|1|.1|
|[Old-scale HP](../../configs/hex_rank2_v3only_ood_randomtriplet_structure0_oldhp_10k.yaml)|update|3e-6|0|3|.1|

BN-fixed uses BatchNorm eval behavior, including source normalization at train
time, but **does not freeze affine parameters or delete BN layers**. Enforce
zero running-buffer drift. The old-scale arm transfers only existing relevant
knobs from `20261019-0754__hex_rank2_codeRecon_adapt_noreplay_addw001_tgw1_recon3_s0_20k`.
Its prediction commitment0.001 is a DIFFERENT loss and must not replace native
image commitment0.1 or be added here. Batch, sampler,10k budget, eval/image
schedule, pooling and test data stay identical to H16. No arithmetic is added.

Interpretation: BN-fixed versus H16 isolates BN train/eval normalization;
old-scale versus H16 tests the LR/decay/reconstruction bundle, not each knob
individually. It is not an exact reproduction of the old adaptation recipe,
and these two arms do not identify BN-by-hyperparameter interactions. A weaker
10k result at3e-6 may indicate slow learning rather than impossibility.
Evaluate raw reconstruction and recognition trajectories, old-style health,
selected best and final, plus frozen-state/finite-loss checks. Best uses each
arm's ACTIVE weighted V3 validation objective; cross-arm scalar validation loss
is not directly comparable after changing reconstruction weight. Source and
full-page health retain original weights to keep those diagnostics comparable.

The following submission record describes engineering checks, not scientific
evidence. Formal outcomes are recorded in the acceptance sections below.

Submitted after four10-step CUDA smoke cases (job247539) and all124 unit tests
(job247549) pass: H22 jobs247550/247551, H23 jobs247552/247553. Each has a fresh
10k budget, ws-ia GPU x1,32GB RAM/4CPU/24h. The preflight verifies exact H21
training subsets,510 images/update, finite weighted component sums, unchanged
teacher/VQ, and the intended BN buffers. Source/full-page health at initialization
matches between H23 arms despite their different active reconstruction weights.
See [engineering audit](../../experiment_records/posthoc/20261025_finetune_controls_preflight/checks.json).

### H22 Acceptance (2026-10-26)

Jobs247550/247551 both reached10000. Compare current-source-map recognition on
the same full OOD test32768 images and old-style test160000 images. Best means
minimum **V3 validation objective**, not maximum test recognition; all six
one-image/cell arms select step500. These are two subset seeds with the SAME
optimization seed0, not independent training-seed replications.

| Subset | Arithmetic coefficient | Best OOD | Best old | Final OOD | Final old |
|---|---|---|---|---|---|
|0|0 (H19)|97.159%|98.697%|97.934%|97.237%|
|0|.0049 (H21)|99.091%|97.564%|99.432%|97.947%|
|0|.0005 (H22)|98.288%|98.013%|98.669%|97.036%|
|1|0 (H20)|99.081%|93.724%|95.016%|92.726%|
|1|.0049 (H21)|99.252%|92.223%|99.359%|93.757%|
|1|.0005 (H22)|99.194%|93.211%|93.695%|91.291%|

Reducing the coefficient improves selected old recognition by0.449/0.988
points relative to.0049, while sacrificing selected OOD0.803/0.058 points.
It does **not** improve late stability: final OOD loses0.763/5.664 points and
old loses0.911/2.466 points. Against no arithmetic, the weak subset0 still gains
0.735 final OOD points, but weak subset1 loses1.321 points. Thus lower pressure
softens the early retention tradeoff without preserving H21's stable final gain.

Weak subset1 has a specific mapping failure, not codebook movement or global
code collapse. At final, source code13 and code14 both have majority label5;
labels5 and a both select code14 as their majority code. Source code14 counts
are355 instances of5 versus345 of a in the balanced512-images/label mapping
pool, so the majority decision is borderline. No code has majority label a.
All2048 OOD a images are therefore wrong under current-source recognition,
out of2066 total test errors. Final OOD oracle is97.345% versus current-map
93.695%: cross-domain mapping ambiguity explains much of the gap, while
representation quality also regresses from best. Do not replace the primary
metric with oracle accuracy or interpret this as stale-map evaluation.

The curves show repeated late majority flips; final source MLCCR16 is15/16,
LMCA117/136=86.029%, sampled addition current-number89.844% versus
run-start-map97.656% and exact-code95.313%. All16 atoms remain active.
Frozen teacher/VQ are exactly unchanged in best/latest. The smaller coefficient
is not a gradient cap: peak logged arithmetic/V3 encoder-norm ratios still reach
25.20%/24.56%. Both arms' validation objectives worsen after step500.

Decision: do not replace.0049 with.0005 as the default or extend these runs.
Keep H21 as a positive but limited pilot, and prioritize paired optimization-seed
replications before declaring a robust arithmetic benefit or optimal weight.
Old-color rendering remains poor (final source recon MSE.133315/.144247).
Evidence: [artifact audit](../../experiment_records/posthoc/20261026_finetune_controls_acceptance/audit.json),
[comparison CSV](../../experiment_records/posthoc/20261026_finetune_controls_acceptance/comparison.csv).

### H23 Acceptance (2026-10-26)

Jobs247552/247553 both reached10000 and select the final checkpoint. All share
the full256-image/color-symbol training pool, identical held-out test pages,
and initial OOD85.065%/old99.999%. No arithmetic or replay is introduced.

| Arm | Best step | Best OOD | Best old | Final OOD | Final old |
|---|---|---|---|---|---|---|
|H16: BN update, LR1e-4, decay.01, recon1|9750|99.988%|98.729%|99.997%|99.229%|
|H23: source BN fixed, otherwise H16|10000|96.509%|99.989%|96.509%|99.989%|
|H23: BN update, LR3e-6, decay0, recon3|10000|99.454%|97.908%|99.454%|97.908%|

BN freezing reduces final OOD by3.488 points but raises old recognition by0.759
points. Encoder AND decoder running statistics/counters are exactly initial
in both checkpoints; affine parameters remain trainable. Thus BN updates help
the OOD/old recognition tradeoff, but are NOT necessary for substantial OOD
fine-tuning: source-BN-fixed still gains11.444 OOD points over baseline.
All1144 final OOD errors occur in pink (pink72.070%; the other seven styles
are100%). This is a style-specific transfer deficit, not a global collapse.

Old-scale optimization loses only0.543 final OOD points versus H16; it does not
reproduce the historical collapse. Raw full-page OOD-val recon MSE is.014383
versus.006018 for H16, consistent with slower/less complete pixel fitting at10k.
This arm changes a bundle of LR/decay/reconstruction weight, not just LR, and
its weighted validation loss cannot be directly ranked against H16's scalar.

Neither intervention fixes old-color rendering. Source-val raw reconstruction
MSE rises from.051199 initially to.125051 (BN fixed) or.106689 (old-scale),
versus.121268 for H16. The inspected BN-fixed source grid retains characters
but renders black/blue/brown as new green/cyan/magenta-like colors. Old content
retention99.989% is not evidence for preserved style/decoder behavior. The
old-scale OOD grid learns the new palette but retains hue errors, notably
gray/pink/peru. Both new arms retain16 active codes and final MLCCR16=1.

Decision: **neither BN freezing alone nor the old optimization bundle alone
explains the old adaptation failure**. The missing factorial cell is no-arithmetic
fine-tuning with BOTH source BN fixed and old-scale HP, holding the successful
batch/sampler/data/budget constant. Historical adaptation also differs in
arithmetic, batch and sampling and20k duration; do not attribute its collapse
to arithmetic by elimination without those matched controls. The interaction
cell is proposed, not submitted. No automatic continuation of these10k runs.

Read-only [acceptance record](../../experiment_records/posthoc/20261026_finetune_controls_acceptance/README.md)
from CPU allocation247904 includes matched configuration checks, full test identity, checkpoint tensor
checks and paired page bootstraps conditional on the fitted checkpoints.
Training scheduler accounting was unavailable; completion is verified from
terminal logs,42 metric rows, saved checkpoints and final summaries, not an
unavailable SLURM exit-status claim.

### H24 Image-Codebook Fine-tuning (2026-10-31)

Question: does allowing observed OOD images to adapt the codebook improve the
one-image/color-symbol subset1 result, and does a frozen plus help under that
moving geometry? Add the missing open-codebook arms to the H20/H21 comparison.
Only codebook policy differs from each corresponding frozen-codebook control.

| Arm | Codebook | Arithmetic | Frozen-codebook reference |
|---|---|---|---|
|[V3-only open](../../configs/hex_rank2_v3only_ood_randomtriplet_structure0_1ppstyle_subset1_opencb_10k.yaml)|image EMA|none|H20 best/final OOD99.081%/95.016%, old93.724%/92.726%|
|[Frozen-plus open](../../configs/hex_rank2_finetune_codeRecon_1ppstyle_sub1_addw0049_opencb_10k.yaml)|image EMA|.0049 MSE, target weight1|H21 best/final OOD99.252%/99.359%, old92.223%/93.757%|

Both start from the ORIGINAL RANK2 macro-best epoch59, not an adapted checkpoint.
The arithmetic arm uses the original codeRecon best12500 with exactly frozen
plus/projector weights. Subset seed1, training seed0, same128 eligible images,
independent-style observed triplets, batch170/510 images, LR1e-4/decay.01,
reconstruction1/native commitment.1, V3 structure0, BN updating, no replay,
10k steps. Eval250, visuals1000 and baseline/best/final; full OOD/old tests only
at initial/selected/final. Best remains the V3-only validation loss selector.
No new arithmetic calibration or target schedule is introduced.

EMA updates exactly once per observed training batch. Inherited source decay.98
and dead-code threshold16 are unchanged: reopening VQ also enables native
low-usage atom replacement. No VQ parameter/projection is added to AdamW, so
zero VQ gradient is EXPECTED even while atoms move. Prediction VQ, source
mapping and all eval/visual forwards cannot update EMA. Prediction snaps onto
the current codebook, not an independent original codebook. This tests the
frozen plus's robustness to code geometry changes, not a still-perfect oracle.

Pre-registered comparison: assess best AND fixed10k final versus each matching
frozen-codebook arm and compare arithmetic on/off under open VQ. A useful
open-codebook improvement requires >=1 OOD percentage point without >1 point
old-recognition regression,16 active codes and MLCCR16=1 at the assessed state.
For frozen-plus benefit use the H21 >=1-point final OOD gain/<=1-point old cost
gate against the NEW matched open-codebook no-arithmetic arm. Report both
continuous deltas even if neither gate passes. No extra test-selected checkpoint.

Track current-map OOD/old recognition, oracle, MLCCR, source identity retention,
atom mean/max L2 displacement, whole EMA state drift, usage/perplexity, raw and
weighted losses, reconstruction/color, plus drift0 and LMCA/addition when present.
Source mapping must be recomputed before EVERY eval. Distinguish semantic
collapse, code identity reassignment and geometric displacement; low addition
accuracy after atom moves need not mean the frozen MLP weights changed.
No automatic continuation, weight tuning or early success claim from smoke.
Formal IDs are registered in [Active runs](../ACTIVE_RUNS.md) after GPU preflight.

Submitted jobs257648/257649, run prefix20261031-1118, after allocation257639
passes127 unit tests and both10-step CUDA smokes. Each smoke observes exactly10
image-EMA updates, zero prediction/eval EMA changes, finite losses and nonzero
encoder/decoder gradients; plus tensors remain exact. Training pools match the
H20/H21 subset1 manifests. These are engineering checks, not evidence of benefit.
See [preflight](../../experiment_records/posthoc/20261031_open_codebook_preflight/README.md).

### H24 Acceptance (2026-10-31)

Jobs257648/257649 both reached10000. All four matched arms select step500 by
V3 validation objective, NOT by test recognition. The evaluation pools are
identical:32768 OOD test fragments and160000 old-style test fragments. Each
checkpoint uses its own refreshed source mapping. Initial OOD/old recognition
is85.065%/99.999%; subset seed1 and optimization seed0 are fixed throughout.

| Codebook | Arithmetic | Best step | Best OOD | Best old | Final OOD | Final old |
|---|---|---|---|---|---|---|
|Frozen (H20)|none|500|99.081%|93.724%|95.016%|92.726%|
|Image EMA (H24)|none|500|99.454%|92.871%|99.521%|91.356%|
|Frozen (H21)|.0049, target1|500|99.252%|92.223%|99.359%|93.757%|
|Image EMA (H24)|.0049, target1|500|99.701%|93.948%|99.493%|92.091%|

Opening VQ without arithmetic removes most of H20's late OOD deficit: final
OOD+4.504 points, but old-identity recognition loses1.369 points. With arithmetic,
opening VQ improves selected OOD/old by.449/1.725 points; final OOD improves only
.134 points while old loses1.666 points. Neither open arm passes the complete
preregistered OOD-gain/old-retention/health gate. The best500 arithmetic-open
checkpoint is an early Pareto improvement over its frozen counterpart, but
its OOD increment is smaller than the registered1-point threshold.

Under OPEN VQ, arithmetic changes final OOD by-.027 points (nine additional
errors; paired-page bootstrap95% CI[-.085,.031]) and old recognition by+.734
points. Selected OOD/old improve by.247/1.078 points. This does not establish
the >=1-point final arithmetic recognition benefit seen under frozen VQ.
All bootstrap intervals condition on these fitted checkpoints, not additional
training seeds; one subset/one optimization seed cannot establish robustness.

**Operator compatibility is a separate positive result.** Read-only GPU
audit257843 attaches the SAME original frozen plus to the no-arithmetic controls
and recomputes current mappings for every best/final checkpoint. No training,
VQ/BN state change or teacher weight change occurs during these probes.

| Codebook | Arithmetic during fine-tuning | Final OOD-val addition number / exact | Final LMCA | Final source MLCCR16 |
|---|---|---|---|---|
|Frozen|none|79.688% /82.812%|101/136 =74.265%|16/16|
|Image EMA|none|60.938% /60.938%|79/136 =58.088%|15/16|
|Frozen|yes|100% /99.219%|136/136 =100%|16/16|
|Image EMA|yes|99.219% /99.219%|135/136 =99.265%|16/16|

Image addition uses128 deterministic held-out random-style triplets (86 unique
pairs), not the complete image-triplet distribution. LMCA evaluates all136
ordered relations on CURRENT source label-majority atoms. In open/no-plus,
source label `a` chooses code11, whose majority label is `6`; all16 codes remain
active and code-majority identities at final are unchanged, but the reverse
label-majority map is not bijective. Its OOD recognition can nevertheless be
99.521% because code-to-label classification and source label-to-code round-trip
health measure different things. Many arithmetic errors also occur outside
`a` relations, so the operator degradation is not just this one mapping defect.
Open/plus retains a healthy majority round trip; its single final LMCA failure
is hexadecimal `2+3=5`, predicted `a`. At best500 its only failure is `5+5=a`,
predicted `5`. Freezing the plus does not guarantee perfect arithmetic once
its input/output atoms move.

The observed-image EMA changes only VQ codebook buffers; VQ gradients remain
zero as intended. Final mean atom L2 displacement is4.069 without plus and3.783
with plus (relative Frobenius displacement6.02%/5.63%). Whole EMA-state max
drift82.68/84.88 includes counts and sums and is NOT an atom-distance metric.
There is no global code collapse: active-code count stays16. H24 no-plus ends
MLCCR15/16, whereas H24 plus ends16/16; both have transient15/16 evaluations.
Arithmetic keeps the moving representation compatible with the pretrained
operator, but this should not be relabeled as a general content-purity gain.

Pixel results do not resolve old-style forgetting. Full-page OOD-val recon MSE
at final is.021045/.021262 (no-plus/plus), versus frozen.023912/.021107. Source
recon is.147459/.142311 versus frozen.144553/.143158 and initial.051199. The
inspected open/plus grid renders new colors well but old black/blue/brown as
green/cyan/pink-like colors. Old content recognition is not old-color retention.
Both validation objectives worsen after500 despite continuing optimization.

Decision: retain these as completed10k results; do not automatically extend
or replace the frozen-codebook default. Replicate the matched codebook-policy
x arithmetic2x2 across optimization seeds before claiming a general interaction.
Opening VQ can stabilize OOD recognition without arithmetic; arithmetic can
preserve operator compatibility without a measurable final recognition gain.
Source-color preservation still needs a separate controlled intervention.

Evidence: [audit protocol](../../experiment_records/posthoc/20261031_open_codebook_acceptance/README.md),
[audit JSON](../../experiment_records/posthoc/20261031_open_codebook_acceptance/audit.json),
[comparison CSV](../../experiment_records/posthoc/20261031_open_codebook_acceptance/comparison.csv).
Completion is verified from logs,42 metric rows and saved final checkpoints;
SLURM accounting was unavailable, so no scheduler exit-status claim is made.
