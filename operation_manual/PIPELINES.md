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
L_v3_total = L_recon + L_v3_structure + L_commit
L_v3_structure = L_content + L_style + L_sample + L_fragment
```

The component weights inside that expression come from the upstream V3 loss
configuration. V5 then applies `v3_loss_weight` to `L_v3_total`.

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
        + ood_self_recon_loss_weight * L_ood_page_recon
        + predicted_image_recon_loss_weight * L_predicted_image_recon
        + triplet_self_recon_loss_weight * L_observed_triplet_recon
        + triplet_v3_structure_loss_weight * L_triplet_v3_structure
```

`L_predicted_image_recon` decodes `pred_vq` with the observed target style.
`L_observed_triplet_recon` instead decodes each observed image's own encoder/VQ
content and style; it never decodes the plus prediction. This distinction is
important when interpreting reconstruction ablations.

## Change rule

When a mode or loss changes:

1. change the implementation in `src/pipelines` or `src/objectives.py`;
2. update `src/pipelines/catalog.py` in the same patch;
3. update config semantics in `CONFIG_REFERENCE.md`;
4. add a catalog/objective test that checks active losses and gradient targets.

This keeps executable behavior, generated run descriptions, and documentation
from drifting apart.
