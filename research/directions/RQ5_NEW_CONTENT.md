# RQ5: Seen-Style Content Expansion

Offline evidence report: [New-Content Fine-Tuning (2026-11-02)](../../reports/2026-11-02-new-content-finetuning-and-codebook-capacity/index.html).
It compares H1-H5 with current-majority recognition and joint code purity,
including the K22 forward/history confound and the unrun new-style/new-only control.

## Question

**Seen-Style Content Expansion (SSCE)** asks whether reconstruction plus VQ
commitment can learn additional visual content classes without the four-term
V3 loss, and whether old-content replay preserves the existing representation.
This is a new-content task, not AGUSA/new-style adaptation or addition training.
Uppercase `ABCDEF` are six new **glyph classes**, distinct from source lowercase
`abcdef`; they are not six new numerical values. No arithmetic is performed.

The positive new-style fine-tuning result in [RQ4](RQ4_AGUSA.md) does not settle
this question: color adaptation can preserve an existing symbol inventory,
whereas this experiment must separate six additional glyphs from the old16.

## H1: Replay x V3 Loss (2026-10-31)

Four matched fresh10k arms start from original MEAN-RANK2/K16 macro-best epoch59,
not any style-adapted checkpoint. Both encoder heads, shared trunk, decoder and
BN statistics train. There is no frozen plus, supervised target, rank penalty,
or auxiliary distillation.

| Arm | Old-content replay | V3 loss weight | Config |
|---|---|---|---|
|R0V0|none|0|[config](../../configs/hex_rank2_newcontent_k22_replay0_v3loss0_s0_10k.yaml)|
|R0V1|none|1|[config](../../configs/hex_rank2_newcontent_k22_replay0_v3loss1_s0_10k.yaml)|
|R1V0|yes|0|[config](../../configs/hex_rank2_newcontent_k22_replay1_v3loss0_s0_10k.yaml)|
|R1V1|yes|1|[config](../../configs/hex_rank2_newcontent_k22_replay1_v3loss1_s0_10k.yaml)|

For domain d, `L_d = MSE(recon,x) + 0.1*L_commit + w_v3*L_v3`.
`L_v3 = L_content + L_style + L_sample + L_fragment`, with native relativity15.
`L_total = L_new + replay_enabled * 1.0 * L_old`.
The V3-loss switch applies to BOTH domains. All arms retain reconstruction and
commitment; "no V3 loss" never means no training objective.

New batch64 pages x6 fragments =384 images each step. Replay adds24 old pages
x16 =384 images, without reducing new-data exposure or changing its sample
order. Batches are full (drop_last). AdamW LR1e-4, weight decay.01, fragment
style decoding, training seed0. Replay doubles image compute; this is a
matched-new-exposure comparison, NOT a matched-compute comparison. Separate
page forwards retain the within-page style/content assumptions. A single
EMA update after backward uses the concatenated detached observed latents.
There is no new/old forward-order-dependent second EMA update.

## Data and Initialization

`../data/HexDigitsV2NewContent` uses the corrected renderer v2, source font,
noise/blur,48x32 RGB fragments and the SAME eight source colors. Each192x48
page contains one permutation of A-F in a single style. Per style:
train256 pages, val64, test256. Train has12288 fragments (256/color/glyph),
val3072 and test12288. Permutations, file names and page pixels are disjoint
across splits; manifest records hashes, seeds, palette and renderer provenance.
Old replay uses only `HexDigitsV2/train`; old val/test are never optimized.

Expand K16 to K22 ONCE. Preserve every original model tensor and all16 atom/EMA
prefix rows exactly. Fit six KMeans centroids to raw encoder features of a
balanced128-page NEW TRAIN subset, without passing character/style labels.
Use them for appended atoms16-21 and initialize consistent EMA sums/counts.
All four arms load the same `expanded_initial.pt` and SHA256. No centroid is
reserved for a particular uppercase label. Old and new images may use ANY atom.
The initial evaluation is after this shared expansion and before optimization.

All22 atoms update through image EMA; VQ optimizer parameters/projections stay
frozen. Native EMA decay.98 and dead-code threshold16 remain unchanged, including
low-usage atom replacement. In the no-replay arms, inactive old atoms can be
recycled; record this as part of the all-open-codebook intervention, not solely
encoder forgetting. A selective-old-atom-freeze control is outside this batch.

## Evaluation and Gates

Evaluate at0,1,every250 and10000. Render new/old reconstruction and code-match
grids at baseline,every1000 and selected best. Plot all individual V3 losses,
their sum, reconstruction, commitment, replay and total optimizer objective.
Store only latest/best_1. Every arm selects best by the SAME label-free **new
validation reconstruction MSE**; never use recognition to select checkpoints.

Before EACH eval, calibrate on16 train pages per style from each domain. Every
one of the22 labels has128 images, with identical style counts. Recompute both
majority directions and one GLOBAL22-label Hungarian assignment. These labels
are diagnostics only; neither initialization nor loss receives them.
Validation uses16 held-out pages/style/domain. Full test, evaluated only at
initial/best/final, uses256 pages/style/domain:32768 old+12288 new fragments,
2048 examples for EVERY label. The old test is a fixed balanced subset of the
larger original source test; it is NOT the historical160000-image full test.

Primary: joint22-class held-out Hungarian oracle, current calibrated Hungarian
recognition for new/old separately, and current majority recognition. Also
report per-style recognition, MLCCR old16/new6/all22, active codes, perplexity,
source identity retention under initial expanded mapping, appended-atom use,
old/new atom displacement and reconstruction. New-only oracle is auxiliary:
it can be perfect while new and old labels incorrectly share the same codes.

H1a: at fixed10k, V3-loss-off is useful if new calibrated Hungarian recognition
>=.90, new MLCCR>=5/6, and >=6 codes are active on new images. Joint success
additionally requires old calibrated recognition>=.95 and joint oracle>=.90.
H1b: V3-loss-on has meaningful incremental benefit only if it gains>=2 points
in new recognition or joint oracle without costing>2 old-recognition points
against its matched replay-policy off arm. Report all continuous deltas.
H1c: replay is helpful if old recognition improves>=2 points while new loss
is<=2 points against its matched V3-weight no-replay arm. These are seed0 pilot
gates, not evidence of optimization-seed robustness or universal V3 necessity.

No automatic extension or weight tuning after observing test results. Review
both selected and final checkpoints. A high new-only score with poor joint
health is class reassignment, not successful expansion of the symbol inventory.

## Execution

Implementation: [pipeline](../../src/pipelines/content_expansion.py),
[entrypoint](../../src/finetune_content.py),
[evaluation](../../src/content_expansion_eval.py),
[generator](../../scripts/generate_hex_new_content.py).
GPU preflight257891 passed36 tests plus24 subtests, exact-prefix/shared-init
checks and four5-step smokes at FORMAL batch sizes. Gradient norms are nonzero
for encoder/decoder; VQ has zero gradients but moves through EMA. All eval
forwards preserve model/BN/VQ state. Smoke is engineering evidence only.
Formal jobs257916/257917/257918/257919 completed10k with prefix `20261031-1525`,
in the table's R0V0/R0V1/R1V0/R1V1 order. See [Archive](../ARCHIVE.md).

## H1 Acceptance (2026-11-01)

All four runs completed10000 steps, with42 expected metric rows, best/latest
checkpoints and initial/best/final full-test summaries. No continuation is
submitted. [Audit and raw comparison](../../experiment_records/posthoc/20261101_ssce_acceptance/README.md)
refresh each checkpoint's balanced mapping and validation counts, reproduce
the saved results exactly, and backfill joint22-class visuals. The shared
initial state has new/old current-majority accuracy58.927%/100%, new/old
calibrated-Hungarian49.333%/100%, and joint test oracle86.182%.

Recognition below uses the CURRENT JOINT calibration majority mapping. Best
means minimum new-validation recon MSE, not highest recognition. All recognition
and oracle numbers are full-test percentages; recon MSE is on validation.

| Arm | Best step | Best new / old | Final new / old | Joint oracle best / final | Final recon new / old |
|---|---:|---:|---:|---:|---:|
|R0V0|10000|64.982 /37.234|64.982 /37.234|38.437 /38.437|.00593 /.51530|
|R0V1|9250|55.623 /33.255|69.409 /39.594|30.853 /40.818|.01461 /.50430|
|R1V0|8750|59.294 /64.954|45.988 /68.466|59.326 /57.562|.29004 /.18810|
|R1V1|250|54.598 /81.647|41.536 /88.580|74.270 /73.477|.33834 /.12108|

Final new/old calibrated-Hungarian recognition is respectively33.643/40.079,
34.212/43.039,47.266/61.423,41.895/85.321 percent. Neither selected nor final
states satisfy the registered new-content/joint-success gates. Replay protects
old content relative to no replay, especially with V3 loss, but does NOT meet
the matched new-content-cost gate. V3 loss with replay improves final joint
oracle by15.916 points, at a5.371-point cost to new calibrated-Hungarian
recognition; this is not an unqualified incremental success.

### What Failed, and What Did Not

1. **Not a persistent one-dead-atom collapse.** Every best/final full joint test
   uses22/22 physical atoms. R1V0 validation uses22 at every recorded step;
   R1V1 validation temporarily misses q10 at250 and q15 at8000, but its selected
   full test uses all22. No-replay validation occasionally uses20 or21 atoms,
   with changing unused IDs. Full per-step IDs are in the audit. The old `?`
   confusion column was an unmapped-label bucket, not an extra VQ atom; new
   figures explicitly distinguish predicted symbols from physical code slots.
2. **Rendering is not one-to-one coding.** R0V0 learns sharp new A-F recon with
   MSE.00593 but only45.752% new-only oracle and38.437% joint oracle. New-only
   code purity is1.0: a code need not mix new glyphs, yet several codes encode
   the same glyph. Old glyphs are also reassigned to new shapes. All slots used
   does not imply all22 glyph identities are preserved, nor does it prove a
   lack of useful reconstruction learning.
3. **EMA recycling is a plausible no-replay failure mechanism.** All22 atoms
   are intentionally open, including the original16. Threshold16 is close to
   the mean count384/22=17.45 for a no-replay image batch; replay doubles the
   pooled batch to768. Unequal occupancy can therefore trigger replacements
   repeatedly. An8-update disposable-final-model probe, with NO optimizer
   steps, recorded54/27 atom replacements in R0V0/R0V1 and zero in both replay
   arms. These are probe counts, NOT recovered historical reset counts. The
   protocol changes EMA count scale as well as replay exposure, which should
   be controlled before attributing differences solely to replay gradients.
4. **Replay has a major BN train/eval mismatch.** The model is shared but new
   and old pages are forwarded separately, in that order. Switching ONLY BN
   from running to batch statistics on fixed validation pages, without any
   parameter/buffer update, gives the following final-checkpoint diagnostic:

   | Arm | Normal eval recon new / old | Batch-stat recon new / old | Joint val oracle normal / batch |
   |---|---:|---:|---:|
   |R1V0|.29004 /.18810|.00733 /.01293|57.244% /58.487%|
   |R1V1|.33834 /.12108|.01315 /.02810|74.858% /77.060%|

   This directly demonstrates a normalization contribution to poor eval
   reconstruction, but does NOT restore one-to-one content. It does not isolate
   encoder versus decoder BN, or prove that a mixed-forward training change
   will fix the problem. Domain-specific batch stats are a diagnostic, not a
   replacement for the official evaluation protocol or an accepted result.
5. **The four-term V3 loss saturates early.** In both V3-on runs, logged new
   V3 loss is2.0033 at step1, .175/.181 at250, and zero at every recorded batch
   from500 onward. Replay-old V3 loss is zero at all recorded training steps.
   These are hinge constraints (`relu(15-ratio)/15`), not a guarantee of one
   atom per glyph. Logs sample batches, so they do not prove every intervening
   batch has zero V3 gradient. Weight1 does not mean a sustained nonzero signal.

### Replay Semantics and Next Decision

There is exactly ONE shared encoder/trunk/content/style path, decoder, K22
codebook, BN state and optimizer. Replay is not a second model or parameter
set. Both image streams train the same model under `L_new + L_old`.
However, two forwards with separate batch statistics and separate nonlinear
page-level V3 losses are NOT identical to concatenating images and doing one
forward. The one pooled image-EMA update does not pool the earlier BN forwards.

Before another formal comparison, prioritize a matched **single mixed-image
encoder/decoder forward**, restoring separate6/16-fragment page axes only for
the V3 loss. Audit train/eval BN behavior and monitor EMA replacements. If
mapping still fails, register a replacement-threshold/count-scale or old-atom
preservation control separately; do not change multiple mechanisms at once.
Do not infer that V3 loss is universally necessary/useless from this factorial,
and do not extend these runs just because reconstruction loss falls.

Evaluation now includes current joint22-label physical-code matching/usage,
joint old/new observed-image reconstruction, and direct decoding of all22
atoms regardless of replay. Baseline/best/final are backfilled for all four
runs; future periodic evaluations use the same visuals. Historical checkpoints,
metrics and official test results remain unchanged.

## H2: Mixed-Forward Continuation (2026-11-01)

User-authorized follow-up: continue the TWO replay arms from their own10k
`latest.pt` for30000 additional updates, cumulative40000. The user also
requested replacing two separate forwards with one mixed-image forward.
This tests whether existing states can recover under shared batch statistics
and longer optimization; it is NOT a clean duration-only or BN-only ablation.
The two arms inherit different10k states, so their post-switch difference is
not a fresh-initialization estimate of V3-loss causality either.

| Arm | Parent | Config | Change |
|---|---|---|---|
|R1V0-MIX40K|R1V0 latest10000|[config](../../configs/hex_rank2_newcontent_k22_mixed_replay1_v3loss0_cont40k.yaml)|mixed image forward; V3 loss0 unchanged|
|R1V1-MIX40K|R1V1 latest10000|[config](../../configs/hex_rank2_newcontent_k22_mixed_replay1_v3loss1_cont40k.yaml)|mixed image forward; V3 loss1 unchanged|

Keep AdamW1e-4/decay.01, reconstruction1, commitment.1, replay weight1,
new64x6 and old24x16 images, all22 image-EMA atoms and BN updating. Flatten
and concatenate all768 images into ONE encoder/VQ/decoder forward, restore
domain page axes before computing the separate V3 objectives, sum losses,
backward once, and apply the existing single pooled EMA update. No mean style
over mixed pages, no arithmetic, no changed loss/EMA hyperparameters.

Restore model/optimizer/BN/EMA exactly; keep the parent's label-free global
best as a checkpoint candidate. Original10k directories remain unchanged.
Legacy checkpoints lack RNG and sampler cursors: the new segment restarts
deterministic shuffle at seed0 and is explicitly not bitwise uninterrupted
training. Initial expanded baseline/current mappings retain their definitions;
new metrics start at10000, then10001,10250,...,40000. Fresh calibration/eval
every250; complete22-code confusion/usage, joint old/new reconstruction and
all-atom decoding every1000, plus baseline/resume/final/global-best.

Primary acceptance is40000-step joint oracle plus new/old calibrated Hungarian
recognition under the original gates. Compare with each parent's10k values and
inspect whether normal-eval reconstruction catches up with train reconstruction.
Report the selected checkpoint as well; it may still belong to the parent
phase. Falling pixel MSE alone is not evidence of better22-class separation.
No automatic extension past40000. Jobs/run names: [Active runs](../ACTIVE_RUNS.md).

GPU preflight259046 passed43 tests/24 subtests and two10-update real resume
probes at the full768-image batch. Model/optimizer restoration is exact; each
active BN updates once; native/domain commitment means agree; evaluation and
all22-code figures leave model state unchanged. [Engineering record](../../experiment_records/posthoc/20261101_ssce_mixed_resume_preflight/README.md).
Submitted jobs259048/259049 under prefix `20261101-1224`, respectively
`hex_rank2_newcontent_k22_mixed_replay1_v3loss0_s0_cont40k` and
`hex_rank2_newcontent_k22_mixed_replay1_v3loss1_s0_cont40k`. No further extension
is pre-authorized. The original H1 conclusions above remain historical facts.

## H2 Acceptance (2026-11-01)

Both jobs259048/259049 completed cumulative40000 steps, with122 metric rows
and all30 periodic22-code visual bundles. Both select step37750 by minimum
new-validation reconstruction MSE. [Read-only GPU audit259160](../../experiment_records/posthoc/20261101_ssce_mixed_acceptance/README.md)
strict-loads initial/parent10k/best/final, reproduces current balanced mapping
and validation counts exactly, and verifies zero eval parameter/BN/VQ drift.
No training continuation or new formal experiment was submitted at acceptance.

Recognition below is full-test CURRENT JOINT calibration majority accuracy;
oracle is the permutation-invariant joint22-class test Hungarian score. Initial
new/old recognition is58.927%/100%; joint oracle86.182%. Best is loss-selected,
not an accuracy peak. Reconstruction is validation MSE.

| Arm / state | Step | New / old recognition (%) | Joint oracle (%) | Recon new / old |
|---|---:|---:|---:|---:|
|R1V0 parent|10000|45.988 /68.466|57.562|.290042 /.188097|
|R1V0-MIX40K best|37750|79.696 /68.692|66.431|.003802 /.003254|
|R1V0-MIX40K final|40000|75.106 /69.357|66.428|.019814 /.018058|
|R1V1 parent|10000|41.536 /88.580|73.477|.338342 /.121084|
|R1V1-MIX40K best|37750|87.826 /73.358|68.364|.003942 /.003348|
|R1V1-MIX40K final|40000|87.817 /73.358|68.362|.004068 /.003699|

Both miss the new-content/joint-success gates. New calibrated-Hungarian
recognition at final is only58.789%/55.037% for V3 weights0/1, despite much
higher current-majority recognition. The latter allows multiple atoms to share
a label and is not evidence of one-to-one content. All22 test atoms remain
active in both arms: dead-code count is not the main problem.

### Old Symbols Are Remapped AND Merged

Final exact old-image assignment agreement with initial is34.186%/25.000%.
Only7/16 and3/16 ORIGINAL physical slots retain their initial majority label.
The separate number of old glyphs retaining their dominant atom is6/16 and4/16.
These identity-sensitive measures alone could reflect a harmless permutation,
but old-only Hungarian oracle also falls from100% to69.019%/73.358%. Thus there
is real loss of separability even after optimally renaming the atoms.

Final test-majority collisions include:

- V3 weight0: `5/f -> q5`, `6/8 -> q11`, `1/3 -> q12`.
- V3 weight1: `2/7 -> q2`, `3/f -> q4`, `0/d -> q12`, `8/e -> q16`,
  and a cross-domain collision `6/A -> q5`.

Current mappings were freshly recalibrated for every audited state. This is
not the historical fixed-source-mapping measurement error. Against its10k
parent, weight0 DOES improve joint oracle by8.867 points, but weight1 loses
5.116 points and15.222 old-recognition points. Neither restores the inventory.

### Good Reconstruction Can Bypass Content Identity

Mixed-forward plus more optimization greatly improves ordinary eval rendering;
selected new/old MSE is about.003-.004 instead of.12-.34 in the replay parents.
This does not isolate BN from training duration, but it rejects the idea that
poor pixel reconstruction remains the only obstruction to useful symbols.

A new no-update probe fixes quantized content and changes only the style input
within each SAME-COLOR validation page. At selected best:

| State / domain | Own fragment style MSE | Same-page mean style MSE | Other glyph's same-page style MSE |
|---|---:|---:|---:|
|Initial / old|.049659|.042672|.048546|
|V3 weight0 best / old|.003254|.095871|.152354|
|V3 weight1 best / old|.003348|.092113|.120709|
|V3 weight0 best / new|.003802|.044819|.108416|
|V3 weight1 best / new|.003942|.049146|.099939|

The same-color style swap barely affects the initial old model, but increases
selected old MSE about47x/36x. Coupled with content-code collisions and sharp
own reconstructions, this supports substantial image-specific, likely glyph,
information in the fragment-style path. It is not a precise decomposition of
glyph versus noise information, nor proof that changing style aggregation alone
will solve the task. The decoder receives both VQ content and per-fragment
style; reconstruction alone need not force all character identity into VQ.

### Why More of the Same Is Not the Next Test

The weight1 arm has ZERO new/old four-term V3 loss in all121 logged training
batches after resume. These hinge constraints are satisfied, not disabled;
this says nothing about every unlogged intermediate batch. A larger outer
weight cannot change a zero loss at those states. Weight0 raw V3 losses are
nonzero but intentionally excluded. Neither observation establishes a
universal failure or necessity of V3 loss.

Joint validation oracle is already near a plateau: means over20-25k versus
35-40k are66.632% ->66.758% (weight0) and68.915% ->68.926% (weight1).
Falling reconstruction loss is therefore not evidence of pending semantic
recovery. Do not extend these states unchanged.

Next proposed diagnostic is to restore **same-page mean-style decoding** from
a healthy shared expanded initialization and separately test old-representation
preservation, rather than continue from already merged10k codes. Original
source pretraining used page_mean; this fine-tuning used fragment style.
For mixed-forward training, mean style must be computed AFTER restoring the
real6/16-fragment page axes, then broadcast within each page before one decoder
forward. Averaging the artificial mixed768-image container would incorrectly
mix colors; current mixed code explicitly rejects that mode. This needs a
registered implementation/control, not just a config toggle. Any old-assignment
distillation or selective-atom preservation is a separate, label-free
intervention. None of these follow-ups is launched or established as a fix.

## H3: Overcomplete K32 Replay Factorial (2026-11-01)

User-authorized two fresh10k runs: replay1, V3 loss0 versus1, K32. Test whether
additional atoms can accommodate new glyphs without merging old identities.
Both start from ORIGINAL RANK2 epoch59, preserve its16 atom/EMA prefix rows,
and share one expansion with16 additional unlabeled new-train KMeans centroids.
They do NOT resume the degraded10k/40k states. Every one of32 atoms may encode
either domain; no atom is assigned a supervised character identity.

| Arm | Config | V3 loss weight |
|---|---|---:|
|R1V0-K32|[config](../../configs/hex_rank2_newcontent_k32_mixed_replay1_v3loss0_s0_10k.yaml)|0|
|R1V1-K32|[config](../../configs/hex_rank2_newcontent_k32_mixed_replay1_v3loss1_s0_10k.yaml)|1|

Other settings unchanged: mixed768-image encoder/VQ/decoder forward, new64x6
and old24x16 per step, per-domain page V3 objectives, fragment-style decoder,
trainable encoder/decoder/BN, AdamW1e-4/decay.01, reconstruction1/commitment.1,
replay weight1, image EMA decay.98/dead threshold16, no arithmetic. Budget10k,
eval250/visual1000 plus baseline/final/best. Shared initialization, seed0 and
matching data streams; two arms differ ONLY in the V3 loss switch.

### Overcomplete Evaluation Contract

For ALL new evaluations with K>L, primary metrics are held-out code purity
and independent-calibration current-majority recognition, not one-to-one
assignment. Hungarian results/mappings are null and absent from plots, not
renamed to purity. Existing K<=L and historical numerical artifacts keep their
definitions. SSCE L remains22, including when reporting old16/new6 subsets.
Current joint TRAIN calibration is balanced128 images per label; full test is
the same45056 images,2048 per label. Neither test nor validation labels enter
loss or checkpoint selection. Best still minimizes NEW validation recon MSE.

Report new/old/joint purity AND recognition: high new-only purity can conceal
a code shared with old content. Keep original-slot/assignment identity,
MLCCR, occupancy/perplexity, per-style scores, all raw/weighted losses and
new/old recon. Plot22 true labels x32 code slots, plus decode all32 atoms.
Log actual native EMA replacement IDs and cumulative counts, including old
slots, because mean image occupancy falls from768/22 to768/32. Do not silently
change EMA threshold or count scale while changing capacity.

At final10k, pilot joint-success targets: new current-majority recognition>=.90,
old>=.95, joint code purity>=.95, at least22 active joint codes and no broad
reconstruction degradation. Review best as well. Original-ID changes alone
are not failure if current recognition/purity remain high. V3-loss incremental
benefit requires>=2-point gain in new recognition or joint purity with<=2-point
old recognition cost versus its matched K32 arm. These are seed0 diagnostics,
not established robust effects.

H3 has a clean V3-loss comparison, NOT a perfectly matched K-only comparison:
H1 K22 used separate forwards and H2 mixed K22 inherited degraded10k states.
Use their purity/recognition as historical context, not proof of capacity
causality. A fresh mixed-forward K22 control would be a separately authorized
follow-up if K32 is promising. No mean-style or preservation change is bundled
here, and no automatic extension beyond10k is authorized.

Engineering smoke and formal job IDs are recorded in [Active runs](../ACTIVE_RUNS.md)
once validation and submission finish. Smoke results are not scientific evidence.

Submitted jobs259191/259192, prefix `20261101-1634`, for the table's weight0/1
arms. [GPU preflight259187](../../experiment_records/posthoc/20261101_ssce_k32_preflight/README.md)
passed146 tests/24 subtests and both10-step full-entrypoint smokes at768 images.

## H3 Acceptance (2026-11-01)

Jobs259191/259192 completed10k with42 metric rows and all10 periodic32-code
visual bundles. [GPU audit259356](../../experiment_records/posthoc/20261101_ssce_k32_acceptance/README.md)
strict-loads initial/best/final and reruns balanced TRAIN calibration,
validation and FULL test for both arms. Saved counts/recognition/purity are
reproduced exactly; no parameter/BN/VQ changes or evaluation gradients.

The test has45056 images,2048 per character. All recognition uses CURRENT
joint calibration majority mapping. Best minimizes new-validation recon MSE;
test labels never choose a checkpoint. Reconstruction below is validation MSE.

| Arm / state | Step | New recognition (%) | Old recognition (%) | Joint purity / recognition (%) | New / old recon |
|---|---:|---:|---:|---:|---:|
|Shared expanded initial|0|91.081|99.426|97.150 /97.150|.541826 /.049659|
|R1V0-K32 best = final|10000|100|100|100 /100|.006083 /.009028|
|R1V1-K32 best|9500|100|99.615|99.720 /99.720|.010363 /.019859|
|R1V1-K32 final|10000|100|99.704|99.785 /99.785|.011177 /.018915|

Both clear the H3 joint-success pilot gates:32 active test atoms, calibration
MLCCR22=1, strong new/old recognition and improved reconstruction. R1V0 has
zero errors across all45056 test images. R1V1 has126/97 errors at selected/final,
all old-content images; both have zero new-content errors. Purity is1 for both
new-only domains; old-only purity equals their old recognition here.

**V3 loss is not needed for this successful seed0 K32 replay recipe.** Weight1
does not meet the registered incremental-benefit gate; it loses.215 joint-purity
points at final, with worse new and old reconstruction than weight0. This is
not a claim that V3 loss is universally harmful or unnecessary. Its logged new
V3 loss is last nonzero at250 and zero from500 onward; logged old V3 loss is
always zero. Unlogged intermediate batches are not characterized by that fact.

### Success Does Not Mean Original Atom Identities Are Preserved

Final old exact-assignment agreement is68.747%/13.071% for weights0/1; only
11/16 and2/16 original slots retain their initial majority label. Fixed-initial
mapping old recognition is68.750%/12.500%, versus current100%/99.704%.
Thus codes migrate substantially without losing current character readability.
A previously frozen downstream operator cannot be assumed compatible.

The no-V3-loss model uses **14 pure atoms for six new glyphs**, with A/B/C/D/E/F
using2/3/2/2/2/3 atoms. Old content uses18 pure atoms. Example recon grids show
color-dependent aliases, such as B using different atoms in different colors.
This is successful overcomplete content recognition, not proof of one-code-per-
glyph or complete content/style disentanglement. Hungarian is intentionally
not used as a gate or presented as a score for these K>L models.

Actual image-EMA replacement events are19993/13432, of which3313/5970 touch
original slots. Repeated replacements are counted, not19993 distinct atoms.
These totals coexist with32 active codes and high final purity; resets alone
are not a collapse criterion, but matter for atom-identity stability and the
forthcoming no-replay comparison.

Initial recognition already reaches91.081% new and99.426% old after unlabeled
KMeans expansion, before any fine-tuning. Attribute the endpoint to the whole
initialization-plus-training recipe, not learning new content from nothing.
H1/H2 K22 are historical context rather than a controlled K-only ablation;
fresh mixed K22 and training-seed replications are still absent. No H3 extension
was submitted. User requested the replay0 factorial completion below instead.

## H4: K32 Without Old-Content Replay (2026-11-01)

User-requested two fresh10k arms complete the K32 replay x V3-loss factorial.
Use the SAME shared expanded original RANK2 epoch59 initialization as H3,
not either trained replay1 best. Compare V3 loss0 versus1 with replay disabled.

| Arm | Config | Old images in optimization | V3 loss weight |
|---|---|---|---:|
|R0V0-K32|[config](../../configs/hex_rank2_newcontent_k32_replay0_v3loss0_s0_10k.yaml)|none|0|
|R0V1-K32|[config](../../configs/hex_rank2_newcontent_k32_replay0_v3loss1_s0_10k.yaml)|none|1|

Against the matched H3 config, only run name and `source_replay_enabled`
change. All32 atoms remain image-EMA trainable; encoder/decoder/BN train;
fragment style, AdamW1e-4/decay.01, recon1/commitment.1 and seed0 unchanged.
Loss becomes `L_new = recon + .1 commit + w_v3 V3_loss`, with NO old loss.
Each step still sees64 new pages x6 fragments =384 images, same new exposure
and page order as H3. The configured mixed mode reduces to one normal page
forward when no old batch exists. It does not average styles across pages.
`old_batch_size` and `replay_loss_weight` stay in config but are inactive for
optimization. Old train images are used only for detached diagnostic mapping.

Old and new calibration/validation/test pools, current-map policy,32-code
visualizations and loss-selected best remain EXACTLY the H3 protocol. Evaluate
old content irrespective of replay. Budget10k, eval250/visual1000, plus
baseline/best/final; no arithmetic and no automatic extension.

Primary question: can new-content recognition/purity remain strong WITHOUT
old-image rehearsal, and how much old-content quality is lost? Report matched
H4-minus-H3 changes at selected best and final. A no-replay noninferiority pilot
requires new/old recognition and joint purity each within2 points of its H3
counterpart at10k, with old>=.95 and new>=.90; no recognition-based checkpoint
selection. Also report code identities, reconstruction, code usage and actual
EMA replacement counts. V3-loss-specific evidence comes from the matched
R0V0/R0V1 comparison, not differences in early best-step choice.

This intervention is matched NEW exposure, NOT matched compute, BN image
composition or EMA count scale: image updates fall from768 to384, and nominal
occupancy from24 to12 images/atom, while native dead threshold16 stays fixed.
If atom recycling increases, do not attribute all forgetting to gradients or
conclude replay is intrinsically necessary. A count-normalized EMA control
would require a separate registration; no silent threshold adjustment here.

Submitted jobs259365/259366 under prefix `20261101-1838`, respectively
`hex_rank2_newcontent_k32_replay0_v3loss0_s0_10k` and
`hex_rank2_newcontent_k32_replay0_v3loss1_s0_10k`.
[GPU preflight259356](../../experiment_records/posthoc/20261101_ssce_k32_replay0_preflight/README.md)
passed147 tests/24 subtests and both10-step full-entrypoint smokes. No-replay
baseline scores match H3 under the same evaluation pool; old training losses
are exactly zero while old-content diagnostic figures/metrics remain present.

## H4 Acceptance (2026-11-01)

Both jobs259365/259366 completed10000 steps; both best checkpoints are9750,
selected only by new-validation reconstruction, not recognition. Read-only
[GPU audit259429](../../experiment_records/posthoc/20261101_ssce_k32_replay0_acceptance/README.md)
reproduces initial/best/final current calibration, val and full-test counts and
scores. No model/BN/VQ updates or gradients occur in evaluation. Configs differ
from their matched H3 counterparts ONLY in run name and replay enablement;
logged old optimization losses are zero. Test remains45056 images,2048 per
label, with balanced independent current joint TRAIN calibration.

| Arm / state | Step | New recognition (%) | Old recognition (%) | Joint code purity (%) | New / old val recon |
|---|---:|---:|---:|---:|---:|
|Shared expanded initial|0|91.081|99.426|97.150|.541826 /.049659|
|R0V0-K32 best|9750|69.214|46.133|52.519|.005130 /.517954|
|R0V0-K32 final|10000|67.936|29.193|39.866|.005324 /.518532|
|R0V1-K32 best|9750|76.017|48.431|55.955|.008780 /.501193|
|R0V1-K32 final|10000|59.928|46.487|50.153|.010720 /.509913|
|Matched R1V0-K32 final|10000|100|100|100|.006083 /.009028|
|Matched R1V1-K32 final|10000|100|99.704|99.785|.011177 /.018915|

Both fail H4 noninferiority and joint-content health gates at best AND final.
Final no-replay-minus-replay changes for V3 weight0/1 are respectively
new recognition -32.064/-40.072 points, old -70.807/-53.217 points, joint
purity -60.134/-49.632 points. Final joint recognition is39.759%/50.153%; it
need not equal purity because mapping is fitted on independent calibration.
No unchanged continuation is justified by the low new reconstruction loss.

### What Was Learned, And What Was Forgotten

New-only code purity remains100% at BOTH best/final states of BOTH arms.
With an auxiliary NEW-TRAIN-only mapping, best new recognition is100% for
both, and final is99.837%/99.935%. Thus the model does learn the six new
glyphs internally; the failed global scores do not mean it cannot separate
A-F. Domain-specific remapping must not replace the joint22-class metric.

Under the official joint calibration map, all3783/2947 best new errors are
mapped to OLD labels. At final,3920/4924 new images are mapped to old labels;
V0 additionally has20 images on a code absent from joint calibration. There
are no new-to-other-new errors under that map. Many old labels now share these
same atoms. For example, V0 final code20 receives ALL test images of old
3/7/9/f (2048 each), most2 and6, plus979 new F images. This is real semantic
merging, not just a code-ID permutation or a stale mapping.

Even OLD-only test code purity drops to32.007%/47.479% at final. Both have
zero original16 slots retaining their initial majority identity; old exact
assignment agreement is0%/3.006%. Final old recon MSE rises to.519/.510,
versus replay1 .009/.019. Old reconstruction grids visibly replace multiple
old glyphs with new glyphs as well as wrong colors. New reconstruction alone
is insufficient to protect the old inventory.

Final full-test active codes are31/32, not a broad dead-code occupancy collapse.
V3 weight1 gives better final old recognition/joint purity than weight0, but
worse new recognition and reconstruction; neither arm is healthy. Its logged
new V3 loss is last nonzero at250 and zero from500 onward. This statement is
about logged batches, not proof of zero gradients on every intermediate step.

### EMA Recycling Is An Important Confound

Actual native replacement events:

| V3 weight | Replay1 total | Replay0 total | Replay0 original-slot events |
|---|---:|---:|---:|
|0|19993|169869|87625|
|1|13432|172861|84814|

Replay0 has8.50x/12.87x as many replacements. These count repeated events,
not distinct dead codes. Removing old pages also halves image-EMA input from
768 to384, changing nominal occupancy from24 to12 per atom while the dead
threshold remains16. Therefore, this is evidence against the CURRENT replay0
recipe, not proof that replay is intrinsically required or that gradient
forgetting alone caused the failure. BN population and gradient composition
also change. The audit finds no accidental old-data training or stale-map bug.

Keep H3 replay1/V3-loss0 as the successful seed0 reference. Before attributing
the gap to replay alone, register an explicit EMA replacement/count-scale
control (for example disabling dead-code replacement in matched replay0/1
arms while keeping image EMA), and inspect retention separately from new-only
learning. Fresh mixed K22 and multi-seed controls remain pending. No further
training or threshold change was submitted by this acceptance task.

## H5: All-New-Style Old16 + New6 (2026-11-01)

User requests the H3 K32 mixed replay1 recipe with BOTH content domains in
unseen colors, comparing V3 loss0 versus1. Old/new now denotes CONTENT ONLY:
`0123456789abcdef` versus `ABCDEF`. No old-style images enter either objective.
Hypothesis: reconstruction plus commitment can learn the combined22-symbol
inventory under a simultaneous style shift, without the four V3 losses.

The user explicitly chose256 train images per color x character for ALL22
classes; val64 and test256. Dataset `HexDigitsV2AllContentOODColors/{old,new}`
contains independent same-style16/6-fragment pages in pink/salmon/gold/lime/
cyan/magenta/gray/peru. Counts:45056 train,11264 val,45056 test fragments.
Reproduce with `scripts/generate_hex_allcontent_ood.py` on a compute node.
Corrected v2 renderer, original font/noise/blur; no glyph or label targets in
optimization. Manifest hashes, split/per-style counts, independent page seeds
and image hashes are audited. No previous data are overwritten.

| Arm | Config | V3 loss weight |
|---|---|---:|
|OOD-R1V0-K32|[config](../../configs/hex_rank2_allcontent_ood_k32_mixed_replay1_v3loss0_s0_10k.yaml)|0|
|OOD-R1V1-K32|[config](../../configs/hex_rank2_allcontent_ood_k32_mixed_replay1_v3loss1_s0_10k.yaml)|1|

Fresh ORIGINAL RANK2 epoch59, not H3/H4 adapted states. Prepare one shared
K32 expansion from unlabeled new A-F OOD TRAIN features: preserve the original
16 atom/EMA rows and all source weights, append16 KMeans centers. Both arms
use exactly this initialization, data order and seed0. KMeans does not use
class labels; changing the new data requires a new provenance-checked expansion.

Same H3 optimizer and objectives: new64x6 + old24x16 =768 images in ONE mixed
encoder/VQ/decoder forward; restore per-domain same-style pages for loss.
Encoder/decoder/BN train, fragment-style decoding, all32 image-EMA atoms,
decay.98/dead threshold16. AdamW LR1e-4/weight decay.01, recon1/commit.1,
replay entire-loss weight1; V3 loss0/1 in BOTH domains. No arithmetic/rank loss.
Total remains `L_new + L_old`. Budget10000, eval250, visuals1000 and initial/
best/final; save latest/best_1 only. Best minimizes new A-F val reconstruction.

Recompute balanced current joint TRAIN calibration every evaluation (16 pages/
style/domain =128 images/label). Val uses16 pages/style; full test256 at initial/
best/final. Report new/old/joint code purity and majority recognition, MLCCR,
usage/perplexity, EMA reset counts, individual losses,22x32 code matches and
all32 atom reconstructions. No Hungarian score for K32>22. Here old recognition
is OLD CONTENT IN NEW COLORS, not original old-style retention.

Pilot gates: final new recognition>=.90, old>=.95, joint purity>=.95, >=22
active joint atoms, no broad reconstruction degradation. V3-loss benefit needs
>=2-point gain in new recognition or joint purity with<=2-point old-content
cost over its matched weight0 arm. Inspect loss-selected best too; never use
test accuracy to select a checkpoint. Failure prompts diagnosis rather than
automatic extension. All conclusions remain seed0 pilot evidence.

The two H5 arms are a matched V3-loss comparison. H5 versus H3 is NOT a pure
palette intervention: old16 TRAIN shrinks10000->256 pages/style, the rendered
pages change, and new-style KMeans changes the appended initialization. H3 is
a reference, not a controlled estimate of the style effect. Original-color
retention would need a separate source-style evaluation; do not infer it from
this run's `old_*` metrics. GPU preflight and formal IDs will be recorded below.

Submitted jobs259544/259545 under prefix `20261101-2151`,
`hex_rank2_allcontent_ood_k32_mixed_replay1_v3loss{0,1}_s0_10k`.
[GPU preflight259534](../../experiment_records/posthoc/20261101_ssce_k32_allcontent_ood_preflight/README.md)
passed149 tests/24 subtests, the complete generated-data audit and both10-step
full768-image smokes. Only run name and V3 loss weight differ BETWEEN arms;
shared expanded SHA is `a35c2ea9eeddceb8dde49269ab2d180b8f1aa7938c67623b8c6dc76a28b2eb03`.
Per job:ws-ia RTX5000 Ada1,32GB/4CPU/24h. No automatic extension.
Both passed startup checks with finite objectives and32 active codes;
completed results are accepted below.

## H5 Acceptance (2026-11-01)

Jobs259544/259545 completed10000 steps and are archived. Read-only
[GPU audit259588](../../experiment_records/posthoc/20261101_ssce_k32_allcontent_ood_acceptance/README.md)
reruns initial/best/final calibration, val and full test. Counts and scores
match saved results exactly, reconstruction within float tolerance; no eval
model/BN/VQ updates or gradients.22 related tests pass. Every1000-step joint
matching/usage/reconstruction and all32-atom visualization bundle is present.

All recognition below uses fresh balanced joint TRAIN majority mapping.
Full test has45056 images,2048 per label, all in NEW colors. "Old" denotes
the16 old CONTENT classes, not source-color retention. Best still minimizes
new A-F validation reconstruction; it is NOT the highest-recognition state.
Reconstruction columns are validation MSE for comparability with the selector.

| Arm / state | Step | New recognition (%) | Old recognition (%) | Joint purity / recognition (%) | New / old recon |
|---|---:|---:|---:|---:|---:|
|Shared expanded initial|0|80.363|83.011|82.289 /82.289|.370802 /.137530|
|OOD-R1V0-K32 best|8500|99.992|99.667|99.756 /99.756|.006378 /.011895|
|OOD-R1V0-K32 final|10000|99.984|99.783|99.838 /99.838|.007266 /.009923|
|OOD-R1V1-K32 best = final|10000|99.194|97.928|98.273 /98.273|.007288 /.011624|

Both pass H5 final gates: new>=90%, old>=95%, joint purity>=95%,32 active
test atoms, improved reconstruction and calibration MLCCR22=1. Full-test
usage perplexity is28.036/28.861 at final. No broad occupancy or semantic
collapse. Weight0 final has2 new +71 old errors =73/45056; selected has1+109.
Weight1 has99 new +679 old errors =778/45056.

### V3 Loss Adds No Benefit In This Pilot

Without V3 loss, final new recognition is+.789 points, old+1.855 points and
joint purity+1.565 points above weight1. Both selected and final recon are
better in weight0. On periodic validation, the joint health criteria are first
met at500 versus1500 steps; this is a convergence diagnostic, not test-based
checkpoint selection. Weight1 fails its registered incremental-benefit gate.

This supports reconstruction plus commitment as a sufficient FINE-TUNING
objective for simultaneous new content and new style in this K32 seed0 recipe.
It does not establish that V3 loss is unnecessary during source pretraining,
nor that all representations/fonts or style shifts behave alike. The shared
unlabeled KMeans expansion already gives82.289% joint recognition at step0;
the result is initialization plus fine-tuning, not from-scratch symbol learning.

The weight1 arm's logged new AND old V3 terms are last nonzero at step1 and
zero at every recorded batch from250 onward. Weight0 still logs nonzero raw
structure terms, but excludes them from its objective. Thus late differences
cannot be attributed to a proven continuous large structure gradient. An early
trajectory/EMA change is plausible, but not isolated here; intermediate
unlogged gradients were not measured. Do not claim a causal mechanism from
the endpoint alone or increase V3 weight merely to keep that loss nonzero.

### Remaining Errors, Reconstruction And Code Identity

Weight1's99 new errors are ALL pink D predicted as E. Pink new recognition is93.555%,
versus100% in the other seven colors. Old pink recognition is87.866%;497 of679
old errors are pink. Combined, pink accounts for596/778 =76.61% of all errors.
The selected/final reconstruction example shows pink D assigned to E and
rendered as E, consistent with content confusion. Old d/5/6 account for
261/150/119 errors respectively across styles. This is localized confusion,
not the H4 global forgetting failure.

Weight0 final has only2 new C errors, one pink and one gray. Old errors mostly
involve f/1 (31/22 cases); worst old-style slice is lime at99.194%. Viewed
joint reconstruction examples recover both glyph identity and the eight new
colors; no broad brown-color or old-content reconstruction failure is evident.
This visual check does not replace a quantitative color-specific diagnostic.

Current readability is not fixed atom identity. Final old exact assignment
agreement with expanded initial is66.858%/11.569%; original-prefix slots
retaining their initial majority label are13/16 versus2/16. Initial-fixed-map
old recognition is81.039%/11.789%, far below current99.783%/97.928%. New glyphs
also use several color-associated aliases (e.g. weight0 A usesq18/q24).
Therefore no one-code-per-glyph/disentanglement or frozen-plus compatibility
claim follows from the high overcomplete purity. Hungarian remains omitted.

Native EMA replacements are21455/18484, including6815/3380 original-slot
events. All32 test codes are active; these reset counts alone are not a collapse
criterion. Mean original-slot L2 drift is15.065/58.433. The better weight0
model actually has MORE replacement events but less accumulated original-slot
drift, further discouraging a single-counter causal explanation.

### Decision

Use H5 weight0 as the all-new-style reference, retaining both best8500 and
latest10000. No unchanged extension or new formal training is submitted.
Next priorities, if authorized, are matched training-seed replications and
separate ORIGINAL-color evaluation of all22 contents (or at least original16)
with fresh mapping/reconstruction. Current `old_*` does not answer that question.
H3 old-style results remain historical reference: H5 also reduces old16 train
data10000->256 per style and changes pages/KMeans initialization. A pure palette
effect or replay necessity cannot be inferred from that comparison.
