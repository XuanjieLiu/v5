# V5 data and loss pipelines

This document is the map for answering two questions:

1. Which data enters a `train` or `adapt` step?
2. Which loss is computed, and which parameters receive its gradient?

Config field definitions remain canonical in
[CONFIG_REFERENCE.md](CONFIG_REFERENCE.md). Metric definitions remain in
[../evaluation.md](../evaluation.md).

## Inspect one config

### projCodeRecon (frozen-V3 image input)

```text
frozen V3 encoder(x_a,x_b,x_c) -> raw z_a,z_b,z_c in R^512
fixed random S[512,d]         -> z_a S,z_b S,z_c S
frozen source atoms E[K,512]  -> projected atoms E S[K,d]
nearest(E S, z_i S)           -> e_a,e_b,e_c in R^d
MLP(concat(e_a,e_b))          -> pred_raw in R^d
STE_nearest(E S,pred_raw)     -> pred_vq in R^d, original atom ID k
L = MSE(pred_vq, stopgrad(e_c)) + .1 MSE(pred_raw, stopgrad(pred_vq))
```

Only the MLP learns. Both source codebook and projection stay exactly fixed.
There is no source-VQ-before-projection shortcut, PCA, trainable projector,
inverse projection, image loss, or 512D regression. For image examples only,
retrieve `E[k]` and decode it with the target image's style. Mapping diagnostics
and LMCA use the same projected VQ; a source mapping cannot be reused blindly.
Initial HEX configs use `d=8`, MLP `512x2`, and `operation_space: fixed_random`.

Print the exact active/inactive losses, data streams, model state, and gradient
destinations for any config:

```bash
python -m src.pipelines.catalog \
  --entrypoint train \
  --config configs/rq3_sdj_c128_k26_h1024x2_semgate165_cap01_s0_200e.yaml

python -m src.pipelines.catalog \
  --entrypoint adapt \
  --config configs/agusa_pred_targetvqce_v3w30_ce001_frozencb_tripletrecon_r1_c128.yaml
```

Every new run also writes the resolved description to:

```text
runs/<run_name>/pipeline.md
runs/<run_name>/pipeline.json
```

The Markdown file is for inspection. The JSON file is for scripts and audits.

## Symbols

| Symbol | Meaning |
|---|---|
| `x_i` | observed image fragment for content `i` |
| `z_c`, `z_s` | raw content and style outputs of the V3 encoder |
| `e_i` | hard VQ content atom selected for `x_i` |
| `k_i` | integer codebook index of `e_i` |
| `pred_raw` | continuous plus-net output before VQ |
| `pred_vq` | hard nearest atom in the forward pass, with STE gradient |
| `F` | addition operator / plus-net |

`stopgrad(y)` has the value of `y` in the forward pass and zero derivative in
the backward pass.

## Code layout

| File | Responsibility |
|---|---|
| `src/train.py` | construct models/loaders, optimizer step, evaluation, logging, checkpoints |
| `src/adapt.py` | adaptation setup, source/OOD optimizer step, evaluation, checkpoints |
| `src/pipelines/catalog.py` | authoritative mode registry and config-to-pipeline explanation |
| `src/pipelines/common.py` | named V3 page forward, encoder-side STE, same-page triplet gather |
| `src/pipelines/adaptation.py` | one complete OOD adaptation batch and all returned loss terms |
| `src/objectives.py` | pure addition, directional, reconstruction, and V3-structure objectives |

The entrypoints orchestrate state. Tensor flow and loss composition live in the
pipeline/objective modules, so a loss should not be reimplemented in an
entrypoint.

## Train modes

`train_input_mode` selects the data graph.

| Mode | Loader(s) per step | Style relation | Main use |
|---|---|---|---|
| `fixed_v3_codes` | cached `[B,3,D]` atoms | fixed at cache creation | plus-only screening with frozen V3 |
| `image` | image triplets `[B,3,C,H,W]` | `a/b/c` styles independent | image-backed plus training or legacy joint runs |
| `v3_page_only` | pages `[B,26,C,H,W]` | one style per page | exact V3 training/control |
| `v3_page_sync` | pages `[B,26,C,H,W]` | one style per page and addition triplet | SSJ-VQ+ |
| `v3_page_plus_triplet` | one page batch plus one triplet batch | page is same-style; triplet may be mixed seen-style | dual-stream RQ3 joint training |

The two joint graphs are intentionally different:

```mermaid
flowchart LR
  subgraph Sync["v3_page_sync: one loader"]
    P1[(same-style 26-fragment page)] --> V31[V3 full forward]
    P1 --> G1[gather a,b,c from that page]
    G1 --> A1[addition forward]
  end
  subgraph Dual["v3_page_plus_triplet: two loaders"]
    P2[(same-style 26-fragment page)] --> V32[V3 full forward]
    T2[(independent-style image triplet)] --> E2[V3 encode plus frozen VQ]
    E2 --> A2[addition forward]
  end
  V31 --> L1{{V3 losses}}
  A1 --> L2{{addition losses}}
  V32 --> L3{{V3 losses}}
  A2 --> L4{{addition losses}}
```

For page modes, the native V3 objective is computed by `forward_v3_page`:

```text
L_v3_total = L_recon + L_v3_structure + L_commit + L_rank_weighted
L_v3_structure = L_content + L_style + L_sample + L_fragment
```

The component weights inside that expression come from the upstream V3 loss
configuration. V5 then applies `v3_loss_weight` to `L_v3_total`.
Rank regularization is zero when disabled in V3; when enabled, the native VQ
tensors must come from the same page forward as the other loss inputs.

The shared addition objective is:

```text
pred_raw, pred_vq = F(e_a, e_b)

L_pred = w_mse MSE(pred_vq, stopgrad(e_c))
       + w_l1 L1(pred_vq, stopgrad(e_c))

L_target = w_target(t) [
    w_target_mse MSE(stopgrad(pred_vq), e_c)
  + w_target_l1  L1(stopgrad(pred_vq), e_c)
]

L_target_vq_ce = CE(code_logits(e_a, e_b), k_c)
```

Only configured positive terms are active. `L_pred` and target-VQ CE update the
plus-net and any reachable `a/b` encoder paths. `L_target` updates only the `c`
encoder path. Integer `k_c` never has a gradient. Projector, commitment, and
symmetry terms are added when their respective weights/switches are active.

The outer train objective is:

```text
L_train = v3_recon_loss_weight * L_legacy_recon
        + v3_loss_weight * L_v3_total
        + triplet_self_recon_loss_weight * L_triplet_recon
        + L_addition
```

## Adapt modes

Adaptation always reads unseen-style pages `[B,26,C,H,W]`. All 26 fragments in
one page share one unseen style. When `source_replay_enabled=true`, the same
optimizer step also reads one independent seen-style page batch and applies the
full native V3 objective as an anchor.

With replay disabled, no source training batch/loss or source BN update occurs;
OOD mode still freezes BN running statistics while allowing parameter gradients.
A configured `source_replay_val_dir` independently enables held-out source loss,
recognition and assignment diagnostics in eval/no-grad mode. Source mapping and
retention evaluation are not replay and do not affect checkpoint selection.

| Mode | OOD objective |
|---|---|
| `zero_shot` | no update; evaluation only |
| `recon_only` | full-page OOD self-reconstruction |
| `triplet_recon_only` | reconstruction of sampled observed `a/b/c` images |
| `pred_only` | prediction-direction embedding distance or target-VQ CE |
| `bifoa` | prediction direction plus scheduled target (`c`) direction |

```mermaid
flowchart LR
  S[(seen-style source page)] --> SV3[V3 page forward]
  SV3 --> SL{{source V3 replay loss}}

  O[(unseen-style OOD page)] --> E[V3 encoder]
  E --> Q[frozen or scheduled VQ]
  Q --> G[gather same-page a,b,c]
  G --> F[frozen or trainable plus-net]
  F --> AP{{prediction loss}}
  G --> AT{{optional c-target loss}}
  Q --> R{{optional observed-image recon}}

  SL --> Total{{total adaptation loss}}
  AP --> Total
  AT --> Total
  R --> Total
```

The adaptation objective is assembled in `forward_adaptation_batch`:

```text
L_adapt = source_v3_loss_weight * L_source_v3
        + L_prediction
        + L_target
        + pred_commit_loss_weight * MSE(pred_raw, stopgrad(pred_vq))
        + ood_self_recon_loss_weight * L_ood_page_recon
        + predicted_image_recon_loss_weight * L_predicted_image_recon
        + triplet_self_recon_loss_weight * L_observed_triplet_recon
        + triplet_v3_structure_loss_weight * L_triplet_v3_structure
```

`L_predicted_image_recon` decodes `pred_vq` with the observed target style.
`L_observed_triplet_recon` instead decodes each observed image's own encoder/VQ
content and style; it never decodes the plus prediction. This distinction is
important when interpreting reconstruction ablations.

### Native codeRecon adaptation

The HEX RANK2 pair uses `bifoa + embedding_distance` with a native C512 content
teacher. HEX pages have 16 fragments (the 26-fragment diagrams above describe
uppercase data). Each OOD page supplies 8 same-style triplets:

```text
OOD page -> trainable encoder -> frozen VQ + STE -> e_a, e_b, e_c
e_a, e_b -> frozen codeRecon MLP -> pred_raw -> same frozen VQ + STE -> pred_vq
observed triplet content + own style -> trainable decoder -> observed images
source page -> full V3 forward -> native V3 loss (including configured rank)
```

Both arithmetic paths stay differentiable through the frozen weights:

```text
L_pred   = .01 * MSE(pred_vq, stopgrad(e_c))
L_target = .01 * MSE(stopgrad(pred_vq), e_c)
L_commit = .001 * MSE(pred_raw, stopgrad(pred_vq))
L_total  = 30 * L_source_v3 + L_pred + L_target + L_commit
         + L_observed_triplet_recon + w_structure * L_triplet_v3_structure
```

`L_pred` and commitment reach `a/b`; `L_target` reaches `c`. With target weight
1 and no warmup, `L_pred + L_target` has exactly the gradients of an undetached
`.01 * MSE(pred_vq, e_c)`, but twice its scalar value. This is gradient routing,
not a guarantee against co-adaptation. Neither codebook parameters/EMA nor the
teacher update. Source replay retains its original BN-statistics behavior;
the OOD forward does not update BN statistics.

The matched arms use `w_structure=0/.1`, both with observed-triplet recon weight
1. The OOD structure term contains only content/style/sample/fragment, not the
source rank regularizer. Reconstruction never decodes the arithmetic prediction.
Validation measures prediction distance once plus commitment and the active OOD
reconstruction/structure terms; source replay loss is diagnosed separately.

The registered 2026-10-17 recon3 pair preserves this graph and both arithmetic
gradients, sets observed-triplet reconstruction weight to 3 and structure to 0,
and starts fresh from the same pretrained models for 20k steps. Arm A uses
encoder/decoder LR `3e-6/3e-6`; arm B uses `3e-6/1e-5`. The decoder override
splits optimizer parameters only, not the forward/backward paths. Source/OOD BN
behavior, source replay weight 30, frozen VQ/teacher, and all other losses stay
unchanged. Foreground-color diagnostics reuse decoded examples and never feed
back into training or checkpoint selection.

## V3-only OOD Fine-tuning

Entry: `src.finetune_v3`; batch forward:
`src/pipelines/v3_finetuning.py`. It does not instantiate a plus-net.

```mermaid
flowchart LR
    O[(OOD same-style page: 16 HEX fragments)] --> E[V3 encoder: trainable BN]
    E --> C[Content VQ: frozen atoms]
    E --> S[Raw fragment styles]
    S --> P[page_mean or fragment]
    C --> D[Trainable decoder]
    P --> D
    D --> R{{Page reconstruction MSE}}
    O --> R
    E --> V{{Four original V3 structure losses}}
    C --> V
    S --> V
    C --> Q{{Native commitment}}
    R --> L{{Full V3 objective}}
    V --> L
    Q --> L
```

`L = w_recon * recon + w_structure * (content + style + sample + fragment) + 0.1 * commit`.
`w_recon = finetune_recon_loss_weight` defaults to1; it also weights the active
validation selector. Complete-page health retains the original weight1.
`w_structure` defaults to1. Setting it to0 retains raw structure diagnostics
but removes their gradients from the optimized objective.
`finetune_update_bn_stats` defaults totrue. False freezes encoder/decoder BN
running statistics and uses them during training, without freezing affine
parameters or removing BN. This is reapplied before every train forward;
validation always uses eval/no-grad. Loss graph and image sampler are unchanged.
No rank loss, replay, arithmetic, or supervised targets. Page-mean pooling
applies only to decoder inputs; structure measures unpooled style.
Source pages only supply refreshed mappings and held-out semantic/identity
diagnostics under eval/no-grad. See the config reference for schedules and
the RQ4 ledger for the matched mean/fragment experiment.

The diagrams show the default frozen-codebook recipe. Opting into
`ood_update_codebook:true` changes ONLY the image-training VQ node to native
EMA updates. VQ parameters/projections remain optimizer-frozen; images, not
predictions, update EMA once per batch. Source decay/dead-code settings are
inherited, including possible atom replacement. Validation/mapping/visualization
are always read-only; inspect atom displacement separately from accumulator
drift in `vis/codebook_drift.png`.

For `finetune_input_mode: same_style_triplet`, replace the page input above with:

```text
OOD same-style page [B,16,C,H,W]
    -> uniform ordered (a,b,a+b), labels only locate observed images
    -> gather images BEFORE encoder [B,3,C,H,W]
    -> unchanged encoder / frozen VQ / decoder / V3 objective
```

`select_finetune_batch` owns this selection. No full-page encoding precedes it.
Each page supplies one triplet, retaining repeated operands/targets. Batch170
contains510 images (full-page baseline32 contains512); `finetune_drop_last`
keeps every training step full. The two structure arms share the same sequence.
Validation has fixed sampled triplets and selects best by its active objective;
all source/OOD recognition, mapping and image diagnostics retain complete pages.
Full-page health losses do not select the triplet checkpoint. This changes the
V3 within-sample content coverage and the across-sample statistics as well as
the image distribution; it is not a random3-fragment control.

For `finetune_input_mode: random_style_triplet`, the dataset instead samples:

```text
uniform valid (a,b,a+b)
    -> independently choose three OOD page records/styles
    -> crop each observed symbol before encoding [B,3,C,H,W]
    -> encoder -> frozen VQ + each image's own style -> decoder
    -> reconstruction + 0.1 * native commitment
```

`RandomStyleV3TripletDataset` owns sampling; no offline data generation is
needed. Colors come from the existing eight OOD styles. Independent draws may
coincide; repeated labels do not force repeated images. Mixed-style inputs
require structure weight0 and fragment style. No arithmetic is evaluated or
optimized. Batch170/drop-last preserves510 image slots; seeded validation is
fixed and its per-image paths/crop positions are saved. Recognition/mappings
and source/OOD visualization still use the unchanged full-page evaluation.

For a reduced-data run, `finetune_train_pages_per_style` selects a fixed balanced
training pool before any triplet draw. At16, only128 pages /2048 HEX images are
eligible; at4, only32 pages /512 images, nested within16 at the same subset seed.
At1, the nested pool is8 pages /128 images, one image per color/symbol.
Sampling still makes independent draws with replacement and retains
the original2048-draw traversal length, so batch170/drop-last remains usable.
The selected pages/counts are in `training_data_manifest.json`; validation and
test are never subsetted by this training-only option.

## Fine-tuning With Frozen codeRecon

Entry: `src.finetune_v3`, `adaptation_mode: v3_frozen_operator_ood`.
Arithmetic helper: `src/pipelines/frozen_operator.py`. It extends the successful
random-style recipe above; it does not use AGUSA's frozen-BN adaptation loop.

```mermaid
flowchart LR
    X[(Same random-style observed triplet)] --> E[Trainable encoder and BN]
    E --> Q[Frozen content VQ with STE]
    E --> S[Each image's own style]
    Q --> D[Trainable decoder and BN]
    S --> D
    D --> R{{Input self-reconstruction}}
    X --> R
    Q --> AB[a and b content]
    Q --> C[c content]
    AB --> F[Frozen pretrained codeRecon]
    F --> P[Frozen nearest VQ with STE]
    P --> LP{{Prediction MSE: c detached}}
    C --> LP
    P --> LC{{Target MSE: prediction detached}}
    C --> LC
```

There is one encoder forward per train batch; all three codes also serve the
existing reconstruction path. Arithmetic never reads labels, changes teacher
weights, directly updates VQ/EMA, or decodes predicted content for training. Target weight1
gives both a/b and c encoder gradients. Gradient diagnostics isolate the weighted
arithmetic/V3 encoder norm ratio without additional forwards or BN updates.
No L1, prediction commitment, replay or mixed-style structure is added.

`L_total = w_recon L_recon + 0.1 L_image_commit + w_add [MSE(pred,sg(c)) + w_target MSE(sg(pred),c)]`

The H21 arms use the same training-only calibrated `w_add=.0049`, `w_target=1`.
Each matches its subset0/1 V3-only control in initialization, RNG, batches, BN,
LR and evaluation. **Best remains selected by the unchanged V3 validation loss**;
combined validation loss and addition accuracy/LMCA are diagnostics only. All
source majority mappings are recomputed at each eval. Source images remain
eval-only. See the config reference for guards and output fields.

H24 enables image-only EMA on the subset1 recipe, with/without frozen plus.
Both use the moving CURRENT atoms for encoding, decoding, prediction snapping
and LMCA. There is no second teacher-specific frozen codebook. Arithmetic can
indirectly change future image EMA updates through encoder gradients, but its
own prediction VQ call remains frozen. A moving/replaced atom can cease to match
the frozen plus's learned geometry; this is part of the hypothesis being tested.

## New-content expansion: `finetune_content`

Entry: `python -m src.finetune_content --config configs/hex_rank2_newcontent_k22_replay0_v3loss0_s0_10k.yaml`.
Unlike `finetune_v3`, this path has distinct old/new vocabularies and optional
old-content replay. It never computes arithmetic.

```mermaid
flowchart LR
    N[New A-F pages: one style per page] --> E[V3 encoder, trainable]
    O[Optional old 0-9/a-f pages] --> E
    E --> C[Raw content]
    E --> S[Fragment style]
    C --> Q[Shared K-code VQ + STE]
    Q --> D[Trainable decoder]
    S --> D
    D --> R{{Reconstruction loss per domain}}
    C --> K{{Commitment loss}}
    C --> V{{Optional V3 loss: four terms}}
    Q --> V
    S --> V
    C -. detached after backward .-> M[One image EMA update per step]
    M -. updates all K atoms .-> Q
```

New/old forwards keep their own intact6/16-fragment page axes. For each domain,
`L = L_recon + .1 L_commit + w_v3(L_content+L_style+L_sample+L_fragment)`.
The optimizer receives `L_new + replay_enabled * replay_loss_weight * L_old`.
Both domains use the same V3 switch. No labels enter either objective or the
K-minus-16 centroid initialization. The common codebook is held fixed during the
loss forwards/backward, then one EMA call uses the pooled detached image
features before the optimizer step. BN updates in the training page forwards;
all eval/mapping/visualization forwards are read-only.

There is ONE encoder (including both heads), ONE decoder, ONE K-atom codebook
and ONE optimizer. Replay does not introduce separate parameters. However,
the legacy `content_forward_mode: separate` calls the shared model twice: new pages first,
old pages second. It sums the two mean objectives and updates shared parameters
once. This is not numerically identical to a single mixed-image forward:
BatchNorm sees two separate batches and updates its shared running statistics
twice; the nonlinear V3 terms are computed separately on intact6/16-fragment
pages. An acceptance probe found a large train/eval BN discrepancy in replay
arms; see [RQ5 acceptance](../research/directions/RQ5_NEW_CONTENT.md#h1-acceptance-2026-11-01).

Evaluation ALWAYS loads both old and new pages, even when replay is disabled.
Each checkpoint recalibrates one balanced22-label mapping. In addition to
per-domain figures, `vis/joint_code_match_*`, `joint_code_usage_*`,
`joint_reconstruction_*` and `codebook_reconstruction_*` cover the complete
inventory. The last family decodes all physical atoms, including unused ones,
with a fixed source-page choice per color; it is not observed-image reconstruction.

The2026-11-01 continuation explicitly selects `content_forward_mode: mixed`:

```text
New [64,6,3,48,32] + old [24,16,3,48,32]
    -> flatten + concatenate [1,768,3,48,32]
    -> ONE encoder -> ONE frozen-for-forward VQ -> ONE decoder
    -> split/reshape into original [64,6,...] and [24,16,...]
    -> native V3 loss per domain -> L_new + L_old -> ONE backward
    -> ONE image EMA update on pooled raw content -> ONE AdamW step
```

Only the image forward is mixed. No V3 loss or page-mean style pooling is
computed over the artificial768-fragment container. Per-domain commitment
is `MSE(raw_content, stopgrad(quantized_content))`, identical to this native
unprojected VQ's commitment objective. The sum of domain losses retains its
original scaling; it is not replaced by a half-sized pooled mean. Active BN
layers update once on all768 images. Upstream `encoder.bn_c/bn_s` are defined
but unused in its native forward; they are not newly enabled by this change.

Continuation restores the parent's latest model/optimizer/EMA/BN into a NEW
directory, preserving the initial baseline and global best candidate. Existing
checkpoints lack RNG/sampler cursors, so seeded shuffle restarts are explicit
in `continuation.json`. This is a forward-mode intervention plus longer training,
not a duration-only control or a fresh matched-initialization comparison.

The new-content dataset, balanced22-class metrics and four-arm decision gates
are documented in [RQ5](../research/directions/RQ5_NEW_CONTENT.md).

H5 uses this SAME mixed768-image path at K32, but both data roots contain ONLY
the eight unseen colors. "Old" means old CONTENT0-9/a-f, not old style; "new"
means A-F. The page still shares a single color, so native V3 page assumptions
are retained. Both domains have256 train images/color/character. See
[H5 protocol](../research/directions/RQ5_NEW_CONTENT.md#h5-all-new-style-old16--new6-2026-11-01).
This is fresh original-source initialization plus unlabeled OOD-new-train
expansion, not a continuation from H3's successfully learned A-F model.

## Change rule

When a mode or loss changes:

1. change the implementation in `src/pipelines` or `src/objectives.py`;
2. update `src/pipelines/catalog.py` in the same patch;
3. update config semantics in `CONFIG_REFERENCE.md`;
4. add a catalog/objective test that checks active losses and gradient targets.

This keeps executable behavior, generated run descriptions, and documentation
from drifting apart.
