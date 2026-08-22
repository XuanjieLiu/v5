# RQ4 - Arithmetic-guided unseen-style adaptation

## Question

Can a label-free arithmetic relation learned on source styles adapt V3's visual
content encoder to color styles excluded from V3 pretraining?

The task is **Arithmetic-Guided Unseen-Style Adaptation (AGUSA)**. The initial
method is **Bidirectional Frozen-Operator Adaptation (BiFOA)**; the active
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
| RQ4-H1 | Frozen arithmetic dynamics improve OOD recognition beyond generic adaptation. | BiFOA vs zero-shot and Recon-only | not supported without source anchor |
| RQ4-H2 | The target-side `c` gradient contributes independently. | BiFOA vs Pred-only | not supported with or without source anchor |
| RQ4-H3 | Latent nearest-VQ dynamics and categorical atom dynamics differ in adaptation utility. | Qualified Teacher B vs Teacher A | blocked by Teacher B gate |
| RQ4-H4 | Source replay preserves the source dictionary while arithmetic gradients adapt unseen styles. | SRJ arithmetic arms vs zero-shot, unanchored adaptation, and Recon-only | partially supported; Recon-only pending |
| RQ4-H5 | Generic OOD self-reconstruction stabilizes the moving encoder beyond matched Pred-only. | Pred + OOD self-recon vs Pred-only | supported for 10k stability, not peak accuracy |
| RQ4-H6 | Operation-conditioned pixel consistency adds information beyond generic OOD reconstruction. | Pred + predicted-image recon vs Pred + OOD self-recon | not supported at weight 1 |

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

These curves occupy panel 3 of `adaptation_curves.png`. They are diagnostics and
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

Therefore corrected metrics restore evidence for OOD content adaptation, but
not yet for arithmetic as its cause. Source replay and the full V3 objective may
produce the same gain without arithmetic. A matched source-replay Recon-only arm
is now the decisive next experiment; no arithmetic-specific claim should be made
before that comparison.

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
