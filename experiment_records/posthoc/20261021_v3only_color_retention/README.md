# V3-only OOD Fine-tuning Acceptance And Color Retention

Reviewed 2026-10-21. Both formal jobs241063/241064 completed10000 steps.
Full-page V3-only fine-tuning achieves near-perfect OOD content recognition
and much better new-color rendering, but forgets substantial old-color rendering.
The evidence implicates joint style-representation, decoder and BN changes;
it does not support a single universal collision of new styles with old vectors.

## Formal Acceptance

Recognition uses each checkpoint's refreshed source-majority mapping on the
complete held-out test splits. Best is the original label-free OOD validation
V3-loss selection, not the highest test accuracy. Each run has42 metric rows
(0,1,250,...,10000). Both selected/latest checkpoints have tensor-exact equality
of the complete VQ state to the source, no addition model, finite losses, and
weighted components summing to the optimizer objective.

| Arm/state | Step | OOD test recognition | Seen test recognition | OOD-val recon MSE | Source-val recon MSE |
|---|---:|---:|---:|---:|---:|
| Mean initial | 0 | .850647 | .999988 | .110471 | .045863 |
| Mean selected | 6000 | .998840 | .981175 | .012244 | .136092 |
| Mean final | 10000 | .999664 | .977619 | .012781 | .189329 |
| Fragment initial | 0 | .850647 | .999988 | .131323 | .051199 |
| Fragment selected | 8000 | .999756 | .980244 | .011399 | .132424 |
| Fragment final | 10000 | .999603 | .983019 | .010953 | .123693 |

Both start from RANK2 epoch59, whose decoder was trained with page-mean style.
Fragment is a pooling intervention at fine-tuning, not a separately pretrained
source. Selected OOD improvement is14.82/14.91 percentage points; selected seen
retention loss is1.88/1.97 points. Majority identities and MLCCR16 stay intact;
the source content errors are small, not an atom-identity collapse. Code health
does not measure whether the decoder still renders the right color.

This establishes a strong arithmetic-free baseline in this protocol. Relative
to earlier codeRecon adaptation, LR, BN policy, page objective, replay and rank
regularization also differ; it is not an isolated arithmetic-removal ablation.

## Read-only Diagnostic Protocol

- Script: [audit_v3only_color_retention.py](../../../scripts/audit_v3only_color_retention.py).
- Final extended audit: SLURM GPU job241117; no login-node Python execution.
- Seed20261021;16 pages per style for each source train, source validation,
  OOD adapt and OOD validation split;128 pages/2048 fragments per split.
- Every page contributes all16 symbols in sorted label order. Source/new style
  palettes are disjoint; calibration train/adapt paths do not overlap evaluation
  validation paths. The same images are reused across arms and interventions.
- Model parameters are frozen throughout. Only temporary BN recalibration
  updates buffers; all buffers are restored and checked exactly afterward.
  No diagnostic model checkpoint is saved and no test data calibrates BN.
- Color error uses the existing input-derived foreground mask and unclipped
  [0,1] RGB units. Chroma is RGB minus its channel mean; this is not DeltaE.
  Extreme mixed-component outputs are recorded, not clipped to hide mismatch.
- Geometry uses the style vectors actually supplied to the decoder: expanded
  page means for mean, raw fragment vectors for fragment. The16-style nearest
  centroid probe is a supervised diagnostic, never an optimization signal.

## New Versus Old Color Error

Balanced validation foreground chroma RMSE, lower is better:

| Arm/state | OOD | Source |
|---|---:|---:|
| Mean initial | .15636 | .11449 |
| Mean selected | .05164 | .21159 |
| Mean final | .05527 | .22458 |
| Fragment initial | .17184 | .12299 |
| Fragment selected | .04860 | .20311 |
| Fragment final | .04979 | .20695 |

Initial source rendering was not perfect: e.g. the selected black example is
already greenish before adaptation. Fine-tuning causes additional failures in
previously better-rendered colors, not a transition from uniformly perfect
source decoding. Examples after mean adaptation include brown becoming pink,
green becoming lime-like, and purple becoming grayish.

## Encoder And Decoder Factorial

Let `s0` be a given image's initial style vector, `st` its adapted style vector,
`D0` the initial decoder and `Dt` the adapted decoder. For crossed combinations,
content is held at the SAME initial quantized atom `c0`, so no content change
can explain the difference. These are compatibility/intervention tests, not
an additive attribution of percentages to modules.

Mean selected, source foreground chroma RMSE:

| Intervention | Error | Interpretation |
|---|---:|---|
| Initial `D0(c0,s0)` | .11449 | Initial reference |
| Adapted full pipeline | .21159 | Source rendering degraded |
| Adapted `Dt(c0,st)` | .21181 | Restoring initial content hardly changes color error |
| Adapted decoder, initial style `Dt(c0,s0)` | .17058 | Keeping the old style vector does not preserve the old rendering function |
| Initial decoder, adapted style `D0(c0,st)` | .50873 | Encoder and decoder no longer use compatible original style coordinates |
| Initial decoder weights, adapted decoder BN, initial inputs | .20259 | BN changes alone can substantially perturb the old readout |
| Adapted decoder weights, initial decoder BN, initial inputs | .16394 | Decoder parameter changes also alter rendering, even with original inputs/BN |

Fragment selected reproduces the same pattern: initial `.12299`, adapted
`.20311`, original style with adapted decoder `.19289`, adapted style with
initial decoder `.48567`. Neither side alone restores the initial system.
The large cross-decoder errors indicate coordinate/scale incompatibility;
they are not normal inference performance or evidence of numerical instability
in the jointly adapted model itself.

## Do New Styles Occupy Old Positions

There is partial current-space overlap, not a universal exact collision.
Using train/adapt centroids and disjoint validation vectors, source style
nearest-centroid accuracy (among all16 styles) drops from1.0 to.6875 in the mean
arm; the fragment counterpart drops from.7583 to.6387. Raw fragment variation
makes these absolute probe values unsuitable for direct cross-arm comparison.
Nearest-centroid accuracy is also not the maximum recoverable style information.

At mean selected, pink/brown centroid separation is only.64 times the larger
within-style validation radius; at fragment selected gold/orange is.14,
pink/brown.42 and lime/green.89. Thus some old/new clusters are much closer than
their variation. Conversely mean cyan/teal, magenta/purple and salmon/orange
are8.3,14.5 and20.9 radii apart. It would be incorrect to describe every new
style as collapsed into an old one.

Distances to the initial old centroids are also saved, but cross-checkpoint
coordinates themselves move. Nearest old identity alone cannot establish
that a new style has taken over the old style's exact code. Style is continuous,
not the frozen discrete content codebook. The crossed-decoder tests are stronger
evidence that both the coordinate system and its readout have changed.

## BN Is A Contributor Not A Complete Fix

Fine-tuning intentionally uses train-mode encoder/decoder on OOD only, unlike
the earlier frozen-BN no-replay arithmetic run. BN statistics therefore become
OOD-specific. Swapping initial/current buffers without matching their weights
can produce very large errors and is not a valid restoration strategy.

For a less arbitrary test, recompute temporary BN moments on a balanced mixture
of source-train and OOD-adapt pages, with all weights/VQ frozen, then evaluate
disjoint validation pages. Mean selected source chroma improves `.21159 ->
.18504` when both encoder/decoder BN are recalibrated, but OOD worsens `.05164
-> .06860`. Fragment selected changes source `.20311 -> .19343`, OOD `.04860
-> .06092`. Encoder-only and decoder-only results are in the raw JSON.

This limited calibration does not recover original source rendering; it shows
BN sensitivity and a domain tradeoff, not an accepted fix or a unique causal
explanation. Calibration batch size, mixture and count are diagnostic choices.

## Decision

The most supported explanation is unanchored style-side co-adaptation:
OOD-only reconstruction/structure training modifies the shared encoder, style
head, decoder and BN together, while no old-domain reconstruction constrains
their previous relationship. Some style clusters approach each other, and the
decoder changes what old vectors render. Frozen content atoms explain why
symbol recognition can remain healthy while color rendering is forgotten.

This is not evidence that forgetting is necessary or that512 style dimensions
cannot represent16 colors. The next controlled test should retain this strong
V3-only recipe and add a modest source-page mixture, e.g.24 OOD +8 source pages
per batch, using the same original V3 objective and frozen VQ. This anchors old
rendering and exposes BN to both domains. Compare against the existing pure-OOD
baseline; do not simultaneously restore arithmetic or a source loss weight30.
That proposal is not submitted in this acceptance turn.

If ordinary mixed-domain fine-tuning still trades colors off, separately test
BN policy and style-side preservation. Old-input reconstruction is preferable
to blindly distilling the original decoder's outputs, since those already
contain color errors. No automatic continuation is justified by these results.

## Artifacts

- [Raw acceptance and intervention statistics](audit.json)
- [Fixed balanced sample manifest](sample_manifest.json)
- [Mean selected source counterfactuals](../../../runs/posthoc/20261021_v3only_color_retention/mean_best_source_counterfactuals.png)
- [Mean selected OOD counterfactuals](../../../runs/posthoc/20261021_v3only_color_retention/mean_best_ood_counterfactuals.png)
- [Fragment selected source counterfactuals](../../../runs/posthoc/20261021_v3only_color_retention/fragment_best_source_counterfactuals.png)
- [Fragment selected OOD counterfactuals](../../../runs/posthoc/20261021_v3only_color_retention/fragment_best_ood_counterfactuals.png)

Reproduce from `v5/` inside a SLURM CUDA allocation with the `xuanjie` environment:

```bash
PYTHONPATH=. python scripts/audit_v3only_color_retention.py
```
