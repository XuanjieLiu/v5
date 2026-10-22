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
