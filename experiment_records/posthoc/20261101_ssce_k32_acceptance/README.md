# SSCE K32 Replay Acceptance

Read-only SLURM GPU audit259356, reviewed2026-11-01. Interpretation is recorded
once in [RQ5 H3 acceptance](../../../research/directions/RQ5_NEW_CONTENT.md#h3-acceptance-2026-11-01).

- [comparison.csv](comparison.csv): initial, loss-selected best and final for
  both replay1 arms. Recognition/purity are FULL held-out test scores;
  reconstruction is validation MSE, not training-batch loss.
- [audit.json](audit.json): per-style scores, active code lists per glyph,
  original-slot identity retention, exact old-image assignment agreement,
  actual EMA replacement totals and logged V3-loss saturation.
- [Reproducer](../../../scripts/audit_content_k32_acceptance.py), run with
  `PYTHONPATH=.` inside a SLURM GPU allocation, never on login.

Unlike an artifact-only review, the audit strict-loads all six requested
states and reruns calibration, validation AND full test. Each mapping is
freshly computed on balanced TRAIN calibration,128 images/label; validation
has128/label and test2048/label. Old32768+new12288 =45056 test images. Exact
saved contingency tables, current-map recognition and purity are reproduced.
Calibration/eval page paths are disjoint and evaluation pools are unchanged.
All model parameters, BN and VQ buffers remain unchanged; all gradients stay
None. Source/expanded checkpoints and run artifacts are not rewritten.

The audit verifies42 expected metric rows,10 complete periodic visual bundles,
step10000 completion, the label-free new-reconstruction selector, weighted
objective sums and native-reset event totals. Best is step10000/9500 for
V3 loss0/1. Hungarian fields are null by the K32>L22 contract.

Replacement totals count **events**, including repeated recycling of the same
slot, not distinct dead codes:19993/13432 overall and3313/5970 in original slots
for V3 weights0/1. Active codes remain32 at both selected/final full tests.
High recognition does not imply stable atom IDs or full color invariance.
