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
