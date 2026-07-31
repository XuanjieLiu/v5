# V5 experiment summary

Last updated: 2026-06-27

## Goal

V5 aims to learn symbolic addition from perceptual uppercase-letter triplets without putting numeric or letter labels into the training loss.

Allowed training signal:

- observed perceptual triplet images `(x_a, x_b, x_c)`;
- V3 same-style page samples whose fragments vary in content and share style;
- V3 content/VQ representations of observed images or same-style page fragments;
- reconstruction or algebraic regularizers that do not use numeric/letter labels.

Disallowed training signal:

- numeric/letter labels as targets;
- majority-code-by-label targets;
- extra same-class positives selected by label.

Related docs:

- `evaluation.md`: how to read every metric and visualization.
- `EXPERIMENT_REPORT.md`: chronological experiment log and reflections.
- `operation_manual/README.md`: commands and config-switch notes.

## Current takeaways

- PCA bottlenecks with MSE+STE run cleanly but do not learn useful addition in short screening.
- Direct VQ-Plus is the S3Plus-style baseline: use V3 content VQ codes directly, run plus-net output through the same frozen V3 VQ with STE, then MSE to the observed target image's VQ content. With an explicit V5-side commit loss and a small train split, it can overfit train addition accuracy past 0.6.
- On the full arithmetic table, Direct VQ-Plus improves substantially with longer fixed-code MSE+L1 training. The best 2026-06-26 variant so far is `lr=3e-4`, `4096 x 4`, reaching eval number acc `0.4026` and final eval number acc `0.3853`.
- The corrected joint-training framework is named Style-Synchronous Joint VQ-Plus, abbreviated `SSJ-VQ+`: V3 trains on original same-style page samples, while Direct VQ-Plus addition triples are gathered from within each page.
- Learned projectors with a reconstruction anchor avoid collapse, but still do not solve addition under MSE+STE.
- Target-image VQ cross-entropy is the strongest label-free signal so far.
- Longer hard-CE training is still useful: the continuation run improved beyond 1000 steps and reached about 0.68 diagnostic number accuracy by step 5000.
- All current `label_free_*` best runs use `use_symmetry: false`.
- The strongest runs use `triplet_split_mode: all`, so eval measures held-out style/page transfer over the same arithmetic pair table, not unseen-pair algebraic generalization.
- Without symmetry constraints, train addition accuracy is especially important: a high eval score under `triplet_split_mode: all` should not be read as proof of learning ELPIS-style compositional generalization.

## Best runs by method

The table reports the best observed eval diagnostic number accuracy for each method family. `train add acc` is `train_number_accuracy`, a labelled diagnostic probe for addition correctness on the train split. These probes do not enter the training loss.

| method | symmetry | split | best run | step | train add acc | train code acc | eval number acc | eval code acc | eval loss | status |
| --- | --- | --- | --- | ---: | ---: | ---: | ---: | ---: | ---: | --- |
| Direct VQ-Plus + MSE+STE | no | all | `lf_direct_vq_plus_mse_ste_5000_20260622` | 5000 | 0.1169 | 0.1039 | 0.1039 | 0.1039 | 7.2470 | weak short-run full-table baseline |
| Direct VQ-Plus + MSE+L1+STE | no | all | `20260626-1344__dvq_l1_h4096x4_lr3e4_50k` | 23000 | 0.6883 | 0.6883 | 0.4026 | 0.3680 | 5.0030 | best full-table Direct VQ-Plus sweep so far |
| Direct VQ-Plus overfit screen | no | random 0.1 | `dvq_fixed_ratio01_h4096x4_c01_lr1e4_5000_20260623` | 3500 | 0.6957 | 0.9130 | 0.0288 | 0.0288 | 22.3687 | train target reached; no generalization |
| PCA d=2/4/8 + MSE+STE | no | all | `lf_pca_d2_mse_ste_200_20260621` | 200 | 0.0519 | 0.0519 | 0.0476 | 0.0476 | 7.9797 | weak signal |
| Learned projector + recon + MSE+STE | no | all | `lf_learned_d4_recon_mse_ste_200_20260621` | 100 | 0.0563 | 0.0563 | 0.0563 | 0.0519 | 8.2213 | recon works, addition weak |
| Target VQ CE, hard/soft | no | all | `lf_vq_ce_hard_resume5k_20260621` | 5000 | 0.7100 | 0.5974 | 0.6797 | 0.5628 | 1.0662 | strongest current branch |
| LR / longer / bigger plus-net sweeps | no | all | `lf_vq_ce_hard_lr3e5_from5k_to6k_20260622` | 5250 | 0.6883 | 0.6147 | 0.6580 | 0.5931 | 1.0019 | best exact-code accuracy so far |

Best loss note:

- For `lf_vq_ce_hard_resume5k_20260621`, best diagnostic number accuracy is step 5000: `0.6797`, with eval code acc `0.5628` and eval loss `1.0662`.
- Best exact code accuracy is `lf_vq_ce_hard_lr3e5_from5k_to6k_20260622` step 5250: `0.5931`, with eval number acc `0.6580` and eval loss `1.0019`.
- Lowest eval loss is `lf_vq_ce_hard_lr3e5_from5k_to6k_20260622` step 5500: `0.9819`, with eval number acc `0.6580` and eval code acc `0.5844`.
- For full-table Direct VQ-Plus, best eval number/code accuracy is step 5000: both `0.1039`. Lowest full-table Direct VQ-Plus eval loss is step 4500: `6.3030`, with eval number acc `0.0952` and eval code acc `0.0866`.
- For full-table Direct VQ-Plus + MSE+L1 at 50k, the `lr=3e-4`, `4096 x 4` sweep is best so far. It first exceeded the baseline final eval number acc at step `17000`, peaked at eval number acc `0.4026` at step `23000`, and ended at eval number acc `0.3853`.
- For the small-split Direct VQ-Plus overfit screen, `train_ratio=0.1` and `4096 x 4` reached train number acc `0.6957` and train code acc `0.9130` at step 3500, but eval number/code acc stayed `0.0288`.
- Best loss, best exact-code accuracy, and best number accuracy no longer pick exactly the same checkpoint.

## Method 1: Direct VQ-Plus + MSE+STE

Config:

- `configs/label_free_direct_vq_plus_mse_ste.yaml`

Symmetry constraints:

- `use_symmetry: false`
- Current run uses `triplet_split_mode: all`.

Model diagram:

```mermaid
flowchart LR
    xa["image x_a"] --> V3A["frozen V3 encoder + VQ"]
    xb["image x_b"] --> V3B["frozen V3 encoder + VQ"]
    xc["image x_c"] --> V3C["frozen V3 encoder + VQ"]

    V3A --> ca["content VQ c_a, 512d"]
    V3B --> cb["content VQ c_b, 512d"]
    V3C --> ct["target content VQ c, 512d"]

    ca --> Plus["plus net, MLP 2048 x 3"]
    cb --> Plus
    Plus --> raw["raw predicted content, 512d"]
    raw --> STE["frozen V3 VQ nearest code with STE"]
    STE --> cpred["pred VQ content"]
    cpred --> MSE["MSE to target VQ content"]
    ct --> MSE
```

Interpretation:

- This is the closest V5 analogue of `S3Plus/VQ/train.py`: S3Plus `model.plus` returns continuous `z_plus` and quantized `e_plus`; this branch trains the quantized output against the target VQ content.
- It is label-free: the target VQ code comes from observed `x_c`, not from numeric/letter labels.
- It deliberately excludes symmetry, CE, PCA, and learned projectors.
- The 5000-step run suggests that direct MSE+STE can reduce distance to the target VQ content and slightly improve diagnostic accuracy, but it still has trouble reliably landing in the correct frozen V3 VQ basin.
- A bug/semantic mismatch was fixed on 2026-06-23: the V3 quantizer is kept in eval mode, so its library-provided commitment loss was zero. V5 now explicitly computes `MSE(raw_content, quantized_hard.detach())`, making `pred_commit_loss_weight` actually affect plus-net training.
- After that fix, small-train-split overfit is possible: with fixed V3 codes, `train_ratio=0.1`, `plus_hidden_dim=4096`, `plus_hidden_layers=4`, `pred_commit_loss_weight=0.1`, the train number probe reached `0.6957`.

### 2026-06-26 Direct VQ-Plus MSE+L1 full-table sweep

Baseline:

- `20260626-1223__dvq_fixed_ratio1_h4096x4_c01_lr1e3_mse_l1_50k`
- fixed V3 codes, full arithmetic table, no symmetry, `4096 x 4`, `lr=1e-3`
- final eval number acc `0.3550`, final eval code acc `0.3333`
- best eval number acc `0.4156` at step `31000`

Four hyperparameter variants were run to 50000 steps. All keep `triplet_split_mode: all`, `train_ratio: 1.0`, fixed V3 codes, MSE+L1, and `pred_commit_loss_weight: 0.1`.

| run | change from baseline | final eval num | final eval code | best eval num | best num step | best eval code | first step >= baseline final |
| --- | --- | ---: | ---: | ---: | ---: | ---: | ---: |
| `20260626-1344__dvq_l1_h4096x4_lr3e4_50k` | lower LR to `3e-4` | 0.3853 | 0.3896 | 0.4026 | 23000 | 0.3896 | 17000 |
| `20260626-1344__dvq_l1_h4096x4_lr1e4_50k` | lower LR to `1e-4` | 0.3463 | 0.3074 | 0.3939 | 42000 | 0.3810 | 20500 |
| `20260626-1344__dvq_l1_h2048x3_lr1e3_50k` | smaller net `2048 x 3` | 0.3290 | 0.2944 | 0.3636 | 36500 | 0.3377 | 36500 |
| `20260626-1344__dvq_l1_h2048x3_lr3e4_50k` | smaller net + `lr=3e-4` | 0.3593 | 0.3377 | 0.3766 | 38500 | 0.3723 | 38500 |

Interpretation:

- Lowering LR from `1e-3` to `3e-4` with the same `4096 x 4` network is the best tradeoff in this sweep: it beats baseline final accuracy and reaches the baseline-final threshold much earlier.
- `lr=1e-4` is more conservative but slower and does not beat the baseline final checkpoint.
- Shrinking the plus-net to `2048 x 3` reduces capacity too much for this MSE+L1 objective; both small-net runs are worse than the best `4096 x 4` run.
- The full-table Direct VQ-Plus branch remains below hard target-VQ CE, but it is no longer merely near-chance after long fixed-code MSE+L1 training.

## Method 1b: Style-Synchronous Joint VQ-Plus (SSJ-VQ+)

Config:

- `configs/ssj_vq_plus_h4096x4_lr3e4_msel1_100k.yaml`

Active run:

- pending 100k run after GPU smoke.

Name:

- Style-Synchronous: each train sample is a V3-style page with same style across fragments.
- Joint: the same V3 page batch updates V3 and the plus-net in one backward pass.
- VQ-Plus: addition still happens by predicting content and snapping it through the V3 VQ codebook with STE.

Model diagram:

```mermaid
flowchart LR
    subgraph Page["one V3 page sample"]
        x0["26 fragments"]
        style["same style"]
        labels["content labels used only to gather triples"]
    end

    subgraph V3["trainable V3"]
        Enc["encoder"]
        VQ["content VQ codebook"]
        Dec["decoder"]
    end

    x0 --> Enc
    Enc --> VQ
    VQ --> codes["content VQ codes for all page fragments"]
    VQ --> Dec
    Enc --> styleCodes["style codes"]
    styleCodes --> Dec
    Dec --> V3Loss["full original V3 loss"]

    codes --> Gather["gather same-page addition triples"]
    labels --> Gather
    Gather --> ca["c_a"]
    Gather --> cb["c_b"]
    Gather --> cc["c_c stopgrad target"]
    ca --> Plus["ContentPlusNet 4096 x 4"]
    cb --> Plus
    Plus --> raw["pred_raw"]
    raw --> PredVQ["V3 nearest VQ + STE, pred_freeze_codebook=false"]
    PredVQ --> pred["pred_vq"]

    pred --> AddLoss["MSE + L1 to stopgrad c_c + commit loss"]
    cc --> AddLoss
    AddLoss --> Total["total loss"]
    V3Loss --> Total
    Total --> Update["AdamW updates plus-net and V3 param groups"]
```

Paper-style PNG:

![Style-Synchronous Joint VQ-Plus architecture](operation_manual/figures/style_synchronous_joint_vq_plus.png)

Interpretation:

- Training uses the original V3 same-style page assumption: one sample contains many content-varying fragments with a shared style.
- Addition triples are gathered from within each page, so V3 never sees a train sample whose fragments mix independent random styles.
- The full original V3 loss, not only reconstruction, anchors content/style disentanglement during joint training.
- The target content `c_c` is detached in the addition loss, so addition does not directly pull the target fragment code toward the prediction.
- With `pred_freeze_codebook: false`, prediction-branch quantization may update the V3 codebook; diagnostics track one-to-one mapping, style leakage, and codebook drift.
- Numeric/letter/style metadata remain diagnostic only and do not enter the loss.

## Method 2: PCA d=2/4/8 + MSE+STE

Configs:

- `configs/label_free_pca_d2_mse_ste.yaml`
- `configs/label_free_pca_d4_mse_ste.yaml`
- `configs/label_free_pca_d8_mse_ste.yaml`

Symmetry constraints:

- `use_symmetry: false`
- Current screening used `triplet_split_mode: all`.

Model diagram:

```mermaid
flowchart LR
    xa["image x_a"] --> V3A["frozen V3 encoder + VQ"]
    xb["image x_b"] --> V3B["frozen V3 encoder + VQ"]
    xc["image x_c"] --> V3C["frozen V3 encoder + VQ"]

    V3A --> ca["content code c_a, 512d"]
    V3B --> cb["content code c_b, 512d"]
    V3C --> ct["target content c, 512d"]

    ca --> PCAa["fixed PCA encode d=2/4/8"]
    cb --> PCAb["fixed PCA encode d=2/4/8"]
    PCAa --> Plus["plus net"]
    PCAb --> Plus
    Plus --> zpred["pred op code"]
    zpred --> PCADec["fixed PCA decode to 512d"]
    PCADec --> STE["V3 quantize with STE"]
    STE --> cpred["pred VQ content"]
    cpred --> MSE["MSE to target VQ content"]
    ct --> MSE
```

Interpretation:

- PCA is fixed and label-free.
- The weak point is optimization: MSE+STE has trouble landing on the correct V3 VQ basin.

## Method 3: learned projector + reconstruction anchor + MSE+STE

Configs:

- `configs/label_free_learned_d2_recon_mse_ste.yaml`
- `configs/label_free_learned_d4_recon_mse_ste.yaml`
- `configs/label_free_learned_d8_recon_mse_ste.yaml`

Symmetry constraints:

- `use_symmetry: false`
- Current screening used `triplet_split_mode: all`.

Model diagram:

```mermaid
flowchart LR
    xa["image x_a"] --> V3A["frozen V3 encoder + VQ"]
    xb["image x_b"] --> V3B["frozen V3 encoder + VQ"]
    xc["image x_c"] --> V3C["frozen V3 encoder + VQ"]

    V3A --> ca["content code c_a, 512d"]
    V3B --> cb["content code c_b, 512d"]
    V3C --> ct["target content c, 512d"]

    ca --> Ea["learned projector encoder"]
    cb --> Eb["learned projector encoder"]
    Ea --> za["op code z_a"]
    Eb --> zb["op code z_b"]
    za --> Plus["plus net"]
    zb --> Plus
    Plus --> zpred["pred op code"]
    zpred --> Dec["learned projector decoder"]
    Dec --> raw["raw predicted content"]
    raw --> STE["V3 quantize with STE"]
    STE --> cpred["pred VQ content"]
    cpred --> AddLoss["MSE to target VQ content"]
    ct --> AddLoss

    ca --> ReconEnc["same encoder"]
    ReconEnc --> ReconDec["same decoder"]
    ReconDec --> ReconLoss["reconstruction loss"]
    ca --> ReconLoss
```

Interpretation:

- The reconstruction anchor prevents the low-dimensional projector from collapsing.
- Current runs show reconstruction improves quickly, but addition accuracy remains near chance.

## Method 4: target-image VQ cross-entropy

Configs:

- `configs/label_free_vq_ce_hard.yaml`
- `configs/label_free_vq_ce_soft.yaml`

Symmetry constraints:

- `use_symmetry: false`
- Current best runs use `triplet_split_mode: all`.
- Therefore the strong eval accuracy should be read as style/page transfer over observed arithmetic pairs, not unseen-pair generalization.

Model diagram:

```mermaid
flowchart LR
    xa["image x_a"] --> V3A["frozen V3 encoder + VQ"]
    xb["image x_b"] --> V3B["frozen V3 encoder + VQ"]
    xc["image x_c"] --> V3C["frozen V3 encoder + VQ"]

    V3A --> ca["content code c_a, 512d"]
    V3B --> cb["content code c_b, 512d"]
    V3C --> targetIdx["target VQ index of x_c"]
    V3C --> targetContent["target content of x_c"]

    ca --> Plus["plus net outputs logits over VQ atoms"]
    cb --> Plus
    Plus --> logits["VQ logits"]

    logits --> HardCE["hard CE to target VQ index"]
    targetIdx --> HardCE

    logits --> SoftCE["optional soft CE"]
    targetContent --> Dist["distance to frozen VQ codebook"]
    Dist --> SoftCE
```

Interpretation:

- This is label-free because the target index comes from the observed target image `x_c`.
- Hard CE is currently stronger than soft CE.

## Method 5: LR / longer / bigger plus-net sweeps

Current branch:

- hard target-image VQ CE;
- `plus_hidden_dim: 2048`;
- `plus_hidden_layers: 3`;
- resume with optimizer state for longer sweeps.
- `use_symmetry: false`.

Big-net candidate:

- `configs/label_free_vq_ce_hard_big.yaml`
- `plus_hidden_dim: 4096`
- `plus_hidden_layers: 4`
- 1-step smoke `smoke_label_free_vq_ce_hard_big_check` passed on GPU.
- 2000-step screening `lf_vq_ce_hard_big_2000_20260622` peaked at eval number acc `0.6147` at step 1000, below the current best `0.6797`.
- The big net learns faster early, but the 2000-step screen did not beat the smaller long-run model.

Model diagram:

```mermaid
flowchart TD
    Base["target-image VQ CE model"] --> Sweep["optimization/capacity sweep"]
    Sweep --> Longer["longer max_steps"]
    Sweep --> LR["learning_rate variants"]
    Sweep --> Bigger["plus_hidden_dim / plus_hidden_layers variants"]
    Longer --> Select["select by eval loss + code/number probes"]
    LR --> Select
    Bigger --> Select
    Select --> Report["update EXPERIMENT_REPORT.md and this summary"]
```

Interpretation:

- This method changes optimization and capacity rather than the label-free target definition.
- Because hard CE is still improving, longer training is the first sweep before changing LR or capacity.

## Update rule

Update this file whenever:

- a run sets a new best for a method family;
- a method is retired or promoted;
- the active best checkpoint changes;
- a new architecture/config family is added.
