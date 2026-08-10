# RQ4 - Arithmetic-guided unseen-style adaptation

## Question

Can a label-free arithmetic relation learned on source styles adapt V3's visual
content encoder to color styles excluded from V3 pretraining?

The task is **Arithmetic-Guided Unseen-Style Adaptation (AGUSA)**. The main
method is **Bidirectional Frozen-Operator Adaptation (BiFOA)**.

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
| RQ4-H1 | Frozen arithmetic dynamics improve OOD recognition beyond generic adaptation. | BiFOA vs zero-shot and Recon-only | pending |
| RQ4-H2 | The target-side `c` gradient contributes independently. | BiFOA vs Pred-only | running seed 0 |
| RQ4-H3 | Latent nearest-VQ dynamics and categorical atom dynamics differ in adaptation utility. | Qualified Teacher B vs Teacher A | blocked by Teacher B gate |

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

## Seed-0 Controlled Pilot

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
  least 19; plus-net and codebook drift must remain exactly zero.
- After seed 0 passes, add seeds 1 and 2. The paired hierarchical bootstrap 95%
  confidence interval lower bound must exceed zero.
- Pre-registered collapse fallback: encoder LR `1e-6`, target weight `.1`.

## Formal Queue

1. Complete Teacher-A Pred-only and BiFOA seed-0 jobs `159127/159128`.
2. Run Recon-only as the next available control.
3. Select only through label-free validation objectives and registered health
   diagnostics; OOD test is read at step 0 and final only.
4. Replicate successful arms with seeds 1 and 2 and run `scripts/analyze_agusa.py`.
