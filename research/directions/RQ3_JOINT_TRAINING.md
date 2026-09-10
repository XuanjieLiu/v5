# RQ3 - Joint training and codebook coupling

## Question

Can source-domain arithmetic pressure improve the content symbols learned by
V3, either during representation formation or after V3 pretraining?

## Status

This direction remains unsupported at seed 0. Random-init static, fixed-scale,
and semantic-gated joint arms failed; a healthy pretrained Teacher-A arm then
matched V3-only but did not improve it. AOST removes operator error with a
perfect supervised oracle, yet its 10k representation gate also fails. Three
unchanged arms now continue from 10k to 30k solely to test delayed dynamics.

## Historical Evidence

| Setting | Decisive evidence | Conclusion |
|---|---|---|
| Early random-style triplet joint run | Applied the V3 objective to three independently styled fragments | Invalid V3 training sample; retired. |
| SSJ C512, frozen codebook | peak eval number `.6017`; final step 200000 `.4719`; final one-to-one `.8843` | No sustained mutual improvement under same-page addition. |
| SSJ C512, open image/prediction codebook | drift `4498.25`; one-to-one `.3195`; eval accuracy `0` | Prediction-driven EMA updates collapse atom identity. |
| C128/K26 hard-CE Teacher A | selected number `.7662`; exact-code `.6190` | A stronger categorical operator is available for a new controlled test. |

The invalid early run does not imply that mixed-style addition is forbidden.
Its error was using a random-style triplet as one V3 sample. In the corrected
design, V3 still receives same-style 26-fragment pages while addition receives
an independent mixed-style stream drawn only from the source palette.

## Phase 1 - Capacity Screen (Complete)

Teacher A (`2048x3`, about 8.97M parameters) is the matched reference. Two
formal seed-0 runs change only MLP capacity:

| Run ID | Capacity | Selected step | Number | Exact code | Decision |
|---|---:|---:|---:|---:|---|
| `V5-RQ3-C128-HCE-H2048X2-S0` | `2048x2` | 16500 | `.7619` | `.6450` | Pass; stronger but larger. |
| `V5-RQ3-C128-HCE-H1024X2-S0` | `1024x2` | 20000 | `.7359` | `.6277` | Pass; smallest qualified baseline. |

Matched controls are C128/K26 epoch 165, frozen V3/codebook, all 231 A-U
ordered relations, independently sampled source-style fragments, no symmetry,
hard target-VQ CE, LR `1e-4`, batch 128, and 20k steps. `best_1.pt` is selected
only by label-free eval CE.

Teacher A's selected reference is number `.7662` and exact-code `.6190`.

- Basic gate: number at least `.60` and exact-code at least `.50`.
- Joint eligibility: number at least `.7162` and exact-code at least `.5690`.
- Choose `1024x2` if it clears both joint thresholds; otherwise choose `2048x2`
  if it clears both; otherwise retain `2048x3`.

Both pass the `.7162/.5690` non-inferiority thresholds. The `1024x2` result is
weaker in number accuracy but slightly stronger than Teacher A in exact-code
accuracy, so it is adequate for the joint test and applies more pressure on V3
than the larger alternatives. Diagnostic accuracies select architecture
eligibility; each checkpoint was still selected only by label-free CE.

## Phase 2 - Direct Static Joint Weighting (Failed)

The method is **Seen-Style Dual-Stream Joint VQ-Plus (SDJ-VQ+)**. V3 and the
`1024x2` plus-net both start from random initialization. This directly tests
whether arithmetic changes the representation learned during V3's semantic
phase, rather than fine-tuning an already formed code assignment.

The joint trainer must use two source-domain data streams:

```text
same-style V3 page [32,26,C,H,W] ---> full original V3 loss -----+
                                                                 +--> one optimizer step
mixed-style addition [128,3,C,H,W] -> hard CE + c target loss ----+
```

- V3 stream: original source train pages; all 26 fragments in a page share one
  style; compute the full original V3 objective.
- Addition stream: each `a/b/c` image is sampled independently, so styles may
  differ, but all belong to the eight source styles.
- Only the V3 page stream updates the EMA K26 codebook. Addition inputs and
  predictions use the current dictionary without EMA updates.
- Addition encoding temporarily freezes BN running statistics while retaining
  gradients into the shared trunk/content head.
- Hard CE updates the plus-net and the `a/b` encoder paths.
- A separated `0.1 * (MSE + L1)` target-direction loss updates only the `c`
  encoder path from step 1. There is no arithmetic reconstruction or symmetry.
- V3 uses its original AdamW settings and epoch schedule: LR `1e-3`, weight
  decay `.1`, and exponential factor `.98` per 20 epochs. Plus uses AdamW LR
  `1e-4`, no weight decay.

Two matched seed-0 arms were planned for 200 V3 epochs (`130000` steps):

1. `v3_loss_weight: 1.0`.
2. `v3_loss_weight: 3.0`.

A no-update gradient audit at random initialization measured V3 encoder norm
`60.76`, prediction CE norm `1.59`, and raw target-direction norm `4.72`.
With target weight `.1`, arithmetic is approximately `3.4%` of the weighted V3
gradient in arm 1 and `1.1%` in arm 2. This is the intended search range for
harmonious joint training.

Both were stopped after the independent V3 reference's semantic-transition
window because neither formed stable symbols:

| V3 weight | Stopped | Peak A-Z one-to-one | Worst gradient ratio | Evidence |
|---:|---:|---:|---:|---|
| `1` | epoch 162 | `.1970` | `389x` | At epoch 135, the `c` target branch gradient was about `1007` versus V3's `14.2`. |
| `3` | epoch 165 | `.3127` | `2983x` | Final diagnostic one-to-one `.0805`, 4 active codes, perplexity `1.76`. |

Hard CE has a degenerate shortcut before V3 atoms become semantic: collapsing
many letters onto one target atom can produce exact-code accuracy near `1.0`
without content recognition. Scalar V3 weighting does not control this because
the V3 gradient can become temporarily tiny while prediction or target
gradients spike.

## Phase 3 - Gradient-Decoupled Health Test (Completed; Parity Failed)

The trainer now applies `arithmetic_encoder_grad_scale` at the `a/b/c` content
tensors. This leaves arithmetic forward values and plus-net gradients unchanged
while scaling only gradients entering V3.

Two random-init, 200-epoch seed-0 arms differ only in this scale:

1. **V3 health control, scale `0`**: plus-net trains online, but V3 receives
   only its original page objective.
2. **Weak joint, scale `1e-3`**: all prediction and target arithmetic gradients
   into V3 are multiplied by `0.001`.

The health control is compared with VVI C128/K26 seed 0, which reaches A-Z
one-to-one `.704` at epoch 160 and `.849` at epoch 165. The control passes if a
diagnostic between epochs 155 and 175 reaches one-to-one at least `.65`, macro
purity at least `.70`, at least 24 active codes, and usage perplexity at least
20. If it fails, fix V5/VVI training parity before interpreting any joint arm.

The weak arm is scientifically positive only if it also passes the health gate,
beats the matched health control's peak one-to-one by at least 2 points, and
eventually passes addition number/exact-code `.60/.50`.

Neither arm passed. The scale-0 control was stopped by the 24-hour limit at
step 126750 (epoch 195), after covering the full semantic-transition window.
Its all-run oracle one-to-one peak was `.3969`; within epochs 155-175 the peak
was `.3383`, versus `.8493` for the VVI seed-0 reference at epoch 165. It ended
at `.2475` with all 26 atoms active and usage perplexity `24.81`. This is not a
classic atom-usage collapse: atoms remain well used but do not become semantic.

The failed control exposed two reproducibility differences:

- V5 sorts page paths, while the original VVI loader preserves filesystem/glob
  order. With the same sampler permutation this produces a different first
  batch and therefore a different lazy k-means codebook initialization.
- V5's page and addition DataLoaders share the global Torch RNG. The 231-item
  addition loader restarts about every two optimization steps and repeatedly
  advances that RNG, changing later page permutations even when arithmetic
  gradients into V3 are scaled to zero.

The frozen addition forward does not update the prediction codebook and its BN
running statistics are explicitly frozen. The control therefore validates zero
arithmetic parameter gradients, but it is not a strict replay of the successful
VVI stochastic trajectory. Its failure cannot be counted as evidence against
joint training.

The scale-`1e-3` arm completed 200 epochs, peaked at `.4143` oracle one-to-one,
and ended at `.3633` with 21 active codes and perplexity `17.44`. It also does
not support the joint hypothesis, but remains scientifically inconclusive
because the matched control failed. In addition, a fixed tensor-gradient scale
did not bound relative pressure: the measured arithmetic/V3 encoder gradient
ratio still peaked at `4.67x` when the V3 gradient became small. Its temporary
exact-code accuracy of `1.0` coincided with a nonsemantic atom collapse and is
not arithmetic success.

Decision ladder:

1. Add a true VVI-exact V3-only replay: original glob order, no addition
   iterator, and the original global RNG sequence shared by page loading and VQ
   sampling. It must reproduce the epoch-160 semantic phase before any new
   random-init joint arm is interpreted.
2. Match the joint arm to that page stream with an independent addition-loader
   generator. Replace a fixed encoder scale with an explicit per-step
   arithmetic/V3 gradient-ratio cap, initially `0.1`, and keep arithmetic off
   until the semantic health gate opens.
3. If scheduled, ratio-capped pressure still fails, initialize from V3 epoch
   165 and the
   qualified `1024x2` operator, then test conservative post-pretraining joint
   fine-tuning rather than applying arithmetic during symbol formation.

## Phase 4 - Exact Parity And Semantic-Gated Joint Test (Completed; Negative)

The next two seed-0 arms share the original VVI filesystem/glob page order and
the original global Torch RNG across V3 page shuffling, validation, and VQ
sampling. Addition loaders use independent generators, and plus-net
initialization runs under RNG preservation, so neither can perturb the V3
trajectory. First-step reporting is disabled and only the validation-page
iterator consumes the VVI stream, matching the original once-per-epoch RNG use.
The exact configs also restore VVI's deterministic cuDNN setting, enforce
deterministic PyTorch/cuBLAS kernels, and execute the V3 optimizer group first.
This removes a previously observed effect where a GPU-resident plus-net changed
GEMM reduction order despite identical inputs and RNG states.

1. **VVI-exact V3-only replay** uses `v3_page_only`: no plus-net and no addition
   iterator are constructed. It tests whether V5 now reproduces the epoch-160
   semantic phase under the original V3 objective.
2. **Semantic-gated joint** starts V3 and the compact `1024x2` plus-net from
   scratch. Plus-net receives hard-CE training from step 1, but arithmetic
   gradients into V3 remain zero through step `107900` (the end of the known
   epoch-165 semantic phase). The allowed encoder scale then warms from zero to
   one over 3250 steps, while every optimizer step caps the applied
   arithmetic/V3 encoder-gradient ratio at `0.1`.

The separate backward implementation leaves plus-net gradients unscaled. It
records both raw and applied arithmetic norms, the chosen scale, and the applied
ratio. Up to step 107900, the joint arm's V3 trajectory should match the pure
control; any earlier divergence is an engineering parity failure, not a
scientific result.

Engineering acceptance before submission:

- the initial V3 state, first page batch, CPU RNG, and CUDA RNG match;
- after one full optimization step, every tensor in the control and pre-gate
  joint `v3_model` state is bitwise identical;
- an immediate-open CUDA smoke has finite V3/addition losses, nonzero V3 and
  plus gradients, and an applied arithmetic/V3 encoder ratio below `.1`;
- the checkpoint contains V3, addition, optimizer, and scheduler state.

Formal results:

| Run ID | Final | Peak/decisive evidence | Decision |
|---|---:|---|---|
| `V5-RQ3-VVI-EXACT-HEALTH-S0` | step 130000/epoch 200 | A-Z one-to-one peak `.4181`, critical epoch 155-175 peak `.4108`, final `.3868` | Did not reproduce historical VVI `.8493`; reproduction gate failed. |
| `V5-RQ3-SDJ-SEMGATE-CAP01-S0` | step 130000/epoch 200 | Pre-gate trajectory matches control; after opening, active codes fall to 2-3; final one-to-one `.2920` | 10% arithmetic cap is destructive on this nonsemantic trajectory. |

The second result does not settle the main post-pretraining hypothesis: its
arithmetic intervention never begins from a healthy symbolic representation.
It does establish that a `.1` gradient-ratio cap is not inherently conservative.

## Phase 5 - Healthy Pretrained Matched Pair (Completed; No Added Gain)

Both arms start from the accepted VVI C128/K26 epoch-165 checkpoint, use the
same source page stream, full original V3 objective, LR `3e-6`, fixed K26
codebook, and 10k-step budget. Both save a true step-0 diagnostic and select
`best_1.pt` by the same V3 validation total loss.

1. **V3-only continuation** has no addition model or addition iterator.
2. **Frozen Teacher-A joint** loads only the `2048x3` Teacher-A weights from its
   selected step 16500. The operator remains in eval mode with zero trainable
   parameters. Hard CE updates only the `a/b` V3 content path; target-gradient,
   symmetry, and arithmetic reconstruction are disabled.

Arithmetic-to-encoder gradients stay off through step 1000, warm over the next
2000 steps, and are dynamically capped at `1%` of the current V3 encoder
gradient. Code-to-number evaluation uses the fixed epoch-165 mapping throughout.

Formal runs:

| Run ID | Job | Run name | Role |
|---|---:|---|---|
| `V5-RQ3-PRETRAINED-V3ONLY-S0` | `160134` | `20260815-2103__rq3_pretrained_v3only_c128_s0_10k` | Matched representation-drift control. |
| `V5-RQ3-PRETRAINED-TEACHERA-CAP001-S0` | `160135` | `20260815-2103__rq3_pretrained_teacherA_frozen_cap001_c128_s0_10k` | Frozen arithmetic intervention. |

CUDA smoke acceptance:

- both step-0 diagnostics are identical, with 26 active codes and one-to-one
  `.8702` on the capped smoke subset;
- Teacher A resolves to source step 16500 and eval number/exact-code
  `.7662/.6234`;
- plus gradient and codebook drift are exactly zero;
- immediate-open raw arithmetic pressure is `272-719x` V3, while the dynamic
  cap holds the applied ratio at exactly `.01`.

Formal result:

| Checkpoint | V3-only one-to-one | Frozen Teacher-A joint | Joint minus control |
|---|---:|---:|---:|
| step 0 | `.8479` | `.8479` | `0` |
| `best_1@5000` | `.8633` | `.8636` | `+.00031` (`+.03` points) |
| final step 10000 | `.8696` | `.8699` | `+.00024` (`+.02` points) |

Both arms keep 26 active codes, perplexity about `25.6`, style leakage about
`.014`, and exactly zero codebook drift. The joint arm keeps plus gradient and
parameter drift at zero; the applied encoder ratio never exceeds `.01`, even
though the raw ratio peaks above `4200x`.

A post-hoc matched Teacher-A evaluation on the V3-only checkpoints gives
addition number/exact-code `.7532/.6320` at best and `.7706/.6537` at final.
The joint arm gives `.7532/.6364` and `.7706/.6580`: number accuracy is exactly
the same, while exact-code differs by only `.43` point. Thus the addition-side
change is also explained almost entirely by ordinary V3 continuation.

Decision criteria:

- Before arithmetic opens, the joint and control V3 diagnostics should remain
  matched within normal deterministic numerical tolerance.
- After opening, the applied gradient ratio must never exceed `.01`.
- The joint arm is positive only if it improves held-out A-Z one-to-one by at
  least 2 points over the matched V3-only arm without violating code usage,
  style leakage, source assignment, or addition gates.

The health gates pass, but the `+2`-point representation gate fails by a wide
margin. This setting is stable rather than collapsed, so the next informative
test is a conservative arithmetic dose response (`.03`, then at most `.05`),
reusing the completed V3-only control. Extending the `.01` run is not indicated.

## Representation Gate

The primary metric is held-out A-Z Hungarian oracle one-to-one accuracy. Also
record code/label purity, active codes, usage perplexity, style leakage, and
assignment agreement against the initial checkpoint. Addition number and
exact-code accuracy are auxiliary health metrics.

A Phase-5 joint arm qualifies only if, at its label-free selected checkpoint
and at step 10000:

- held-out A-Z oracle one-to-one is at least 2 points above the matched
  pretrained V3-only continuation;
- active codes are at least 24 and usage perplexity is at least 18;
- style leakage rises by no more than `.05`;
- addition number/exact-code remain at least `.60/.50`.

Both arms are checkpointed by the same label-free V3 validation total loss.
Representation accuracies remain diagnostics only. Seed 0 does not qualify, so
seeds 1 and 2 are not triggered.

## Engineering Validation

- Train/test palettes are exactly `black, blue, brown, green, orange, purple,
  red, teal`.
- A 10k-triplet audit found no OOD style and `98.35%` mixed-style triplets.
- Both capacity configs passed 10-step CUDA smoke: finite CE, nonzero plus
  gradients, zero V3 gradients, and correct checkpoint layer shapes.
- SDJ-VQ+ unit tests cover independent target weights, target/prediction
  gradient isolation, BN-stat freezing with encoder gradients, V3-only LR
  scheduling, and Hungarian diagnostics.
- Gradient scaling tests and CUDA smoke verify that scale `0` gives exactly zero
  arithmetic encoder gradient, scale `1e-3` gives a nonzero scaled gradient,
  and both leave hard CE, target loss, and plus-net gradient unchanged.

Smoke results establish implementation health only and are not scientific
evidence.

## Phase 6 - AOST Perfect-Operator Sufficiency Test (10k Complete; 30k Continuation)

**Arithmetic-Oracle Sufficiency Test (AOST)** asks whether arithmetic can shape
V3 symbols when operator error has been removed as a confound. Its intervention
is **Hungarian-Canonical Frozen Operator Joint Training (HCFO-JT)**.

The oracle teacher is deliberately supervised and is an upper-bound diagnostic,
not a label-free method. The epoch-165 C128/K26 V3 is evaluated on source train
pages, and Hungarian matching defines one canonical atom for each A-Z label.
Both teacher inputs and targets use those canonical atoms while fitting the same
`2048x3` code-logits architecture as Teacher A on all 231 A-U ordered pairs.

**Canonical Arithmetic Table Accuracy (CATA)** is the fraction of those 231
pairs whose predicted atom exactly matches the canonical result atom. The
teacher must reach CATA `1.0` and worst-pair target probability `.99` for five
consecutive evaluations. Failure exits nonzero and blocks all joint jobs.

The formal oracle teacher passed at step 6000: CATA `1.0`, table CE `.000198`,
worst-pair target probability `.998184`, and minimum correct-class margin
`6.595`. The three joint arms then completed their registered 10k phase.

Labels are removed from the optimization path after teacher pretraining. Every
joint arm starts again from the original epoch-165 V3, uses same-style pages for
the full V3 objective, and uses independently styled seen-palette triplets for
hard CE against the observed `x_c` VQ index. The plus-net and K26 codebook are
frozen; only the `a/b` prediction path transmits arithmetic gradients.

Three matched seed-0 10k arms are registered:

| Arm | Frozen operator | V3 weight | CE weight | Purpose |
|---|---|---:|---:|---|
| Matched Teacher A | ordinary qualified Teacher A | `100` | `.01` | Control for operator quality at the same scalar coupling. |
| HCFO-JT | perfect Hungarian-canonical teacher | `100` | `.01` | Test whether perfect dynamics improve representation purity. |
| Weak HCFO-JT | same perfect teacher | `100` | `.001` | Test whether the oracle pressure is otherwise too strong. |

Arithmetic encoder gradients are disabled through step 1000 and warm to full
scale over 2000 steps. The old relative-gradient cap is disabled because it
would make `.01` and `.001` converge to the same effective pressure whenever
both saturate the cap. Raw and effective arithmetic/V3 gradient ratios remain
monitored.

The primary endpoint is held-out A-Z Hungarian one-to-one at step 10k and the
label-free selected checkpoint. HCFO-JT must exceed both the matched Teacher-A
arm and the completed V3-only continuation by at least 2 points, retain at
least 24 active codes and perplexity 18, and increase style leakage by no more
than `.05`. A purity decrease is first treated as a dose problem; the weaker
arm is interpreted before rejecting the sufficiency hypothesis.

### 10k acceptance

| Arm | Selected step | Selected/final V3 one-to-one | Final addition number/code | Active / perplexity | Outcome |
|---|---:|---:|---:|---:|---|
| Matched Teacher A, CE `.01` | 5000 | `.8645/.8698` | `.7662/.6407` | `26/25.64` | Healthy control; no gain over V3-only `.8696`. |
| Perfect oracle, CE `.01` | 7000 | `.8680/.8545` | `.8268/.6667` | `26/25.55` | Selected gain stays below the 2-point gate; later representation degrades. |
| Perfect oracle, CE `.001` | 5000 | `.8638/.8668` | `.8182/.6667` | `26/25.61` | Lower dose avoids most damage, but remains `.30` points below Teacher A at 10k. |

All three arms retain all atoms, low style leakage (`.0135-.0149`), and exactly
zero plus/codebook drift. This rules out collapse as the explanation. The
perfect operator transfers more arithmetic competence to image triplets, but
does not improve V3 symbol purity at the registered endpoint. AOST therefore
fails its `+2`-point sufficiency gate at 10k.

The late trajectories are mixed rather than conclusively converged. Teacher A
and weak oracle one-to-one still rise slowly from 5k to 10k, at rates comparable
to the V3-only continuation; strong oracle declines after its step-7000 peak and
its arithmetic/V3 encoder-gradient ratio reaches `.84` at step 10000. To test
for delayed benefit without changing the intervention, all three `latest.pt`
checkpoints resume with optimizer state for 20000 additional steps, ending at
step 30000. This continuation is a separate long-horizon diagnostic: it cannot
erase the failed 10k endpoint, and success still requires comparison against
the V3-only trajectory rather than an arm's own starting point.

Teacher A and oracle CE `.01` have completed 30k. Teacher A briefly reaches
`.8768` at step 21000 but ends at `.8599`, below the registered +2-point gate.
Oracle `.01` never exceeds its step-7000 `.8680` peak and falls to `.7785` at
30k. Thus the original `.01` decline is not a simple delayed-recovery phase;
the `.001` continuation remains active.

## Phase 7 - Oracle Dose Escalation And Recovery Test

The CE `.01` oracle arm loses one-to-one quality after its early peak, but this
does not by itself prove a terminal failure: stronger arithmetic pressure could
first reorganize atom assignments and later recover a cleaner partition. Two
fresh, matched 30k arms test that trajectory at CE weights `.1` and `1.0`.

Both start from the original epoch-165 V3 and the same gated oracle operator;
they do not resume a lower-dose checkpoint. V3 weight remains `100`, the
codebook/operator remain frozen, and arithmetic uses the same 1k delay plus 2k
warmup. Current source majority mapping is recomputed before every evaluation;
fixed-mapping accuracy is retained only as an identity-control metric.

The recovery hypothesis requires more than a late increase from a low point:
the 30k endpoint or label-free selected checkpoint must exceed matched V3-only
one-to-one by 2 points while retaining at least 24 active codes and perplexity
18. CE `.1` versus `1.0` tests whether any recovery survives a tenfold increase
in arithmetic pressure.

### Dose escalation result

The recovery hypothesis is not supported. CE `.1` briefly reaches one-to-one
`.8855` at step 6000, still below the `.8896` gate, then falls monotonically to
`.5770` at 30k. Its mapping agreement drops to `8/26`, while active codes and
perplexity fall to `25/20.98`. CE `1.0` collapses much faster: after arithmetic
opens it ends with one-to-one `.1167`, only 4 active codes, perplexity `2.27`,
and mapping agreement `1/26`.

The completed CE `.001` continuation also provides no delayed benefit: it peaks
at `.8677` at step 12000 and ends at `.8478`. Across `.001/.01/.1/1.0`, stronger
pressure improves arithmetic fitting but progressively damages V3 semantics.
The `.1` transient is scientifically interesting, but it is neither large enough
nor stable enough to pass the AOST sufficiency gate.

## Phase 8 - Direct Triplet Reconstruction Control

The frozen-oracle CE `.01` setting is rerun from the epoch-165 V3 with a strictly
frozen K26 codebook and frozen oracle plus-net. Both arms retain full source V3
page replay and train the encoder/style path/decoder. The only matched difference
is whether each random-style addition triplet is also reconstructed from its own
encoder-produced content atom and style embedding at weight `1.0`.

This is not predicted-image reconstruction: `pred_vq` never enters the decoder.
The comparison asks whether target-image preservation on the arithmetic data
stream stabilizes representation learning independently of operator quality.
Jobs `165398` (no recon) and `165399` (direct triplet recon) were canceled before
starting because their image-based addition eval used only one image triplet per
arithmetic construction. They contain no scientific result.

The corrected runs use `eval_image_triplets_per_pair: 16`. Each operand cycles
over all eight seen styles twice and changes page on the second cycle, giving 16
distinct, deterministic image triplets per construction. Heatmap cells now report
the mean of those 16 trials; metrics record the minimum and maximum denominator
per pair. Training, LMCA, and MLCCR are unchanged. The replacement jobs retain
the same no-reconstruction versus direct-triplet-reconstruction intervention.
The first eval-16 replacements `165405/165406` were stopped and deleted because
their figures omitted the V3 structure sum, its four components, and commitment
loss. Final replacements `165423/165424` record and plot those losses while
continuing to monitor full V3 diagnostics, code prediction CE, and every
raw/weighted loss component.

### Phase 8 result

Direct triplet reconstruction does not rescue AOST. The no-reconstruction arm
peaks at A-Z oracle one-to-one `.8680` at step 7000 and ends `.8545`; its robust
16-image-per-pair addition number/exact-code accuracies peak at `.8233/.6753`.
The reconstruction arm reaches a slightly higher transient one-to-one `.8717`
at step 5000 and selected addition `.8347/.6859`, but ends at one-to-one `.8499`,
LMCA `.9134`, MLCCR A-U/A-Z `.9524/.9615`, and current/fixed number accuracy
`.7573/.8195`. The widening current/fixed gap shows late code-semantic remapping.

Both arms remain below the matched V3-only final one-to-one `.8696` plus the
registered two-point margin. Reconstruction therefore improves the operator's
transient image-level fit but provides no sustained source-symbol benefit. The
source V3 structure hinge is zero on all logged training batches, so replay is
effectively reconstruction plus commitment rather than an active structural
constraint.
