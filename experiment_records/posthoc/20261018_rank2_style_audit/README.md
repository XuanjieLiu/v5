# RANK2 Reconstruction And Style Audit

Reviewed 2026-10-18. Formal jobs `232377/232378` both completed 20000 steps.
No formal training was started during acceptance. Diagnostics ran on SLURM GPU
job `234345`; no saved model checkpoint was modified.

## Formal Acceptance

All recognition values below use each checkpoint's current source-majority map
on the complete held-out test sets. Best means the original label-free
validation-objective selection, never a post-hoc accuracy-selected checkpoint.

| State | Selected step | OOD recognition | Seen recognition |
|---|---:|---:|---:|
| Initial RANK2 | 0 | .850647 | .999988 |
| Previous recon1 best | 6000 | .878906 | .999725 |
| A: recon3 best | 16500 | .837799 | .994669 |
| A: recon3 final | 20000 | .825531 | .991575 |
| B: recon3 + decoder LR1e-5 best | 14000 | .813873 | .993919 |
| B: recon3 + decoder LR1e-5 final | 20000 | .750275 | .912063 |

Each new run has 41 expected metric rows: 1,500,...,20000. Both keep exact
teacher and complete VQ state equality to their pretrained sources, verified
from checkpoint tensors. LMCA and MLCCR16 remain 1.0, and majority identities
are stable. The declining recognition reflects individual encoding errors,
not a swapped majority code dictionary. These metrics do not imply perfect
per-image encoding when the majority mapping stays healthy.

OOD validation addition number/exact accuracy is A best `.799805/.789063`,
final `.786133/.777344`; B best `.793945/.767578`, final `.668945/.619141`.
Raw triplet reconstruction MSE reaches `.044508/.044537` for A best/final
and `.037779/.043147` for B. Lower reconstruction loss does not imply better
content recognition or preservation of the old domain.

## Audit Protocol

- Deterministic seed `20261018`; 16 pages per style, all 16 digits per page.
- Source centroids: 128 source train pages; reference within-style radius:
  128 disjoint source validation pages; OOD statistics: 128 OOD validation pages.
- Every style and digit has equal count. No OOD test examples were used for
  latent/decoder fitting or BN calibration.
- Style vectors are continuous 512D, NOT quantized. The actual decoder uses
  page-mean style, so distances compare these means within each checkpoint's
  current coordinate frame. Nearest-source identity alone is not collapse.
- Input-derived foreground diagnostics reuse VVI's outer-border mask protocol.
  RGB/chroma values use [0,1] units without prediction clipping; chroma is RGB
  with its channel mean removed, not perceptual DeltaE. Valid mask fraction
  averages .271. Noise and shape errors can affect these measurements.
- Main audit results are balanced diagnostic samples, not full-domain estimates
  or evidence across seeds. Raw paths and results accompany this document.

## New Styles Versus Old Style Vectors

At A best, all 16 pages of each shown new style choose the listed source center
under Euclidean distance. The final column divides centroid distance by the
mean radius of the corresponding held-out old-style cluster.

| OOD style | Nearest old style | Centroid L2 | Old-cluster radii |
|---|---|---:|---:|
| cyan | blue | .865 | 20.4 |
| gold | orange | 2.432 | 4.2 |
| gray | purple | 4.120 | 7.8 |
| magenta | brown | 7.556 | 11.3 |
| peru | brown | 5.601 | 8.4 |
| pink | brown | 5.145 | 7.7 |

Some associations align with the visible errors: gray renders purple and
magenta/peru render brown-red or pinkish. But the new styles are several old
cluster radii away, not identical old-style vectors. Cosine and L2 do not always
agree (e.g. lime); raw coordinates across checkpoints also change scale.
Therefore the evidence supports unfavorable style geometry/readout, not a
claim that all new styles have collapsed onto old styles.

Replacing the actual OOD style with its nearest old centroid makes A-best
foreground chroma RMSE worse: `.13329 -> .18218`. A cyan fragment becomes blue
under this replacement but is cyan-like with its own style. Zeroing or
shuffling style makes it worse still (`.2730/.3057`). Style is supplied and used
by the decoder, and the actual new vectors contain useful extra information.

## Rendering Versus Recognition

These measurements all use the SAME balanced OOD pages, not the training loss.
The recon1 checkpoint is an earlier-budget reference, not a matched-step arm.

| State | Pixel MSE | Foreground RGB MAE | Foreground chroma RMSE |
|---|---:|---:|---:|
| Initial | .11768 | .23904 | .15756 |
| Previous recon1 best | .06692 | .16145 | .15056 |
| A best | .04643 | .12815 | .13329 |
| A final | .04550 | .12667 | .13450 |
| B best | .03897 | .11485 | .12124 |
| B final | .04400 | .12066 | .12341 |

Rendering did improve, but some colors remain systematically wrong, and content
recognition got worse. In particular A-best magenta chroma error remains .274,
lime .174, gray .128. Gray is WORSE than its initial .034. Averaged improvement
does not mean every style improved.

## Controlled Probes

1. **Correct content atom, same style and decoder.** Re-estimate label-majority
   atoms from current source samples and substitute the correct atom only as an
   explicitly label-using diagnostic. A-best chroma `.13329 -> .13151` is a very
   small change. Content mistakes do not explain most remaining color error.
2. **Free style tensor, fixed content and decoder.** Fit one temporary page-mean
   style vector per 8 OOD validation pages for 200 Adam steps, LR .03, ordinary
   MSE. Same-image chroma `.13342 -> .11500` for A best. This tests local
   expressivity, not generalization or an adaptation method; substantial
   residual error remains and some individual styles get worse.
3. **BN interventions.** Current weights with initial BN buffers can become
   numerically extreme; this is a coordinate/statistics mismatch, not proof
   that those old buffers should be restored. Mixed-style batch-stat decoding
   is worse (`.13329 -> .2097`). Proper recalibration on source train + OOD adapt
   also worsens A-best OOD chroma to `.1680` (decoder only), or `.1649` (both
   encoder/decoder). It is not a demonstrated quick fix. All buffers are restored.
4. **Gradient conflict.** Four balanced source32/OOD8 batches reproduce source
   train-mode then OOD eval-mode, comparing weighted source V3 loss30 against
   weighted triplet reconstruction3. At A best, median cosine is `-.404` for
   the whole decoder and `-.752` for decoder.linear_s. At B best the style-input
   layer cosine is `-.769`. Source/OOD decoder gradient norm ratios are only
   `.394/.290`, so OOD gradients are NOT simply too small. This is local evidence
   of competing objectives, not a proof of the sole cause over the full run.
5. **Temporary decoder-only fit.** From A best, freeze encoder, codes and BN;
   optimize only a temporary decoder for 200 Adam steps, LR1e-4, on one adapt
   page/style, with ordinary MSE and NO replay/arithmetic. Evaluate disjoint
   balanced validation pages before/after. OOD chroma improves
   `.13329 -> .10636` (20.2%), but source chroma worsens `.06097 -> .09171`
   (50.4%). Encoder assignments are exactly unchanged. The decoder has additional
   usable capacity with the existing style vectors, but preserving old rendering
   while adapting new colors remains an unsolved tradeoff. No fitted checkpoint
   was saved and this is not a formal method result.

## Decision

- Do not extend these two runs unchanged or increase the global reconstruction
  weight/decoder LR again on the evidence available.
- Keep recon1 best as the recognition reference. Recon3 and a faster decoder
  buy better average rendering at the expense of content/seen-domain stability.
- Next isolate rendering: freeze the content encoder/trunk, codebook and
  operator; compare decoder-only versus style-head + decoder adaptation,
  with matched source rendering retention. A small style-side adapter is an
  alternative if the shared trunk cannot move without degrading content.
- Treat source/OOD gradient balance and BN policy as separate registered
  ablations. The observed conflict does not justify blindly removing replay.
- If testing a foreground-balanced RGB/chroma loss, derive masks from input
  images only and keep an ordinary-MSE control. This requires a separate
  experiment; it was NOT added to the completed runs.
- No new formal task is submitted in this acceptance turn.

## Artifacts And Reproduction

- [Formal acceptance statistics](acceptance.json)
- [Balanced sample manifest](sample_manifest.json), [main diagnostics](audit.json)
- [Gradient/BN results](mechanisms.json), [calibration paths](calibration_manifest.json)
- [Old recon1 rendering reference](recon1_reference.json)
- [Temporary decoder probe](decoder_probe.json)
- [A-best style distances](../../../runs/posthoc/20261018_rank2_style_audit/A_best_style_distances.png)
- [A-best controlled examples](../../../runs/posthoc/20261018_rank2_style_audit/A_best_counterfactuals.png)
- [Decoder-only held-out examples](../../../runs/posthoc/20261018_rank2_style_audit/decoder_probe_ood_counterfactuals.png)

On a SLURM GPU, with the `xuanjie` conda environment, from `v5/`:

```bash
PYTHONPATH=. python experiment_records/posthoc/20261018_rank2_style_audit/audit.py
PYTHONPATH=. python experiment_records/posthoc/20261018_rank2_style_audit/mechanisms.py
PYTHONPATH=. python experiment_records/posthoc/20261018_rank2_style_audit/decoder_probe.py
```
