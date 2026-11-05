# H22/H23 Acceptance Audit

Read-only acceptance of four10k runs, reviewed2026-10-26 in CPU allocation247904.
No model forward,
training, BN recalibration, test-based checkpoint selection or new experiment.
The script requires a SLURM allocation. Training jobs247550-247553 have terminal
completion messages,42 expected metric rows, final summaries and step10000
checkpoints. Historical `sacct` was unavailable (slurmdbd connection refused);
this report does not claim a scheduler exit status that could not be read.

- [audit.json](audit.json): audit job ID, exact config differences, checkpoint
  tensor checks, per-style results/error cells, visual-sample statistics,
  paired bootstrap intervals and subset1's final source mapping.
- [comparison.csv](comparison.csv): best/final results for four new arms and
  five matched historical references.
- [RQ4 H22/H23 conclusions](../../../research/directions/RQ4_AGUSA.md#h22-acceptance-2026-10-26).
- Reproduction script: [audit_finetune_controls.py](../../../scripts/audit_finetune_controls.py).

OOD/old means full-test current-source-map recognition (32768/160000 images),
not maximum validation accuracy. Source mappings are refreshed by training
evaluation. All states/runs have identical ordered evaluation page lists.
Best is selected by each arm's active V3 validation objective; arithmetic does
not select checkpoints. H23's changed reconstruction coefficient makes its
scalar objective incomparable across arms, so raw recon is reported separately.

Matched configs and exact training/validation manifests are checked. Historical
full-data H16 predates training-manifest export; the new H23 manifests cover
the same configured complete2048-page pool, and their data-generator manifest
hashes are checked. This does not retroactively recover a missing H16 manifest.

The audit checks finite weighted component sums, best selection,16-code usage
diagnostics, exact frozen VQ in all best/latest checkpoints, exact plus tensors
in arithmetic arms, and exact initial encoder/decoder BN buffers in BN-fixed.
No existing training code or checkpoint is changed.

Bootstrap intervals use2000 paired resamples of OOD test pages, stratified by
the eight styles. They are conditional on fitted checkpoints, not evidence of
robustness across optimization seeds. Subsets0/1 both use optimization seed0.

Inspected figures: weak-subset1 adaptation curves, BN-fixed final source recon,
and old-scale final OOD recon. Character retention and color retention remain
distinct: BN-fixed preserves old recognition but recolors old images; old-scale
learns the new palette with residual hue errors.

No unchanged continuation is recommended. The missing BN-fixed + old-scale
no-arithmetic interaction cell and independent paired training seeds are only
proposals, not submitted tasks.
