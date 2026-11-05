# H21 Matched Frozen-Arithmetic Acceptance

Read-only GPU audit247023, 2026-10-25. Both formal jobs246943/246944 completed10k.
Canonical interpretation: [RQ4 H21 acceptance](../../../research/directions/RQ4_AGUSA.md#h21-acceptance-2026-10-25).

- [comparison.csv](comparison.csv): full OOD/seen test recognition and pixel/assignment diagnostics.
- [audit.json](audit.json): matched-artifact assertions, exact VQ/teacher checks,
  per-style/confusion counts, paired bootstrap and post-hoc addition evaluation.
- `model_sub0/` and `model_sub1/`: effective V3 configs emitted by the existing
  loader during read-only inference; no checkpoint or new training data.

Each subset compares its no-arithmetic control with a fresh frozen-operator
run. Best selection is the same V3-only validation objective, step500 in all
four runs; final is step10000. No test-driven checkpoint selection or tuning.
Full OOD test has32768 images,256 per style/symbol cell. Seen test has160000.
Current mappings are re-estimated from512 balanced source-validation pages.
Post-hoc addition reuses the same128 random-style validation triples (86 unique
pairs); LMCA covers all136 ordered pairs. Neither is exhaustive image-triplet
OOD test accuracy. Missing control training objectives are not imputed: their
post-hoc weighted arithmetic values only describe the frozen probe.

Paired bootstrap uses2000 resamples of OOD test pages within each style, seed
20261025. Confidence intervals are conditional on fitted checkpoints and do
not measure optimization-seed variability. There are two subset seeds but
only one optimization seed.

Reproduce inside an allocated GPU job, never on the login node:

```bash
PYTHONPATH=.:scripts python scripts/audit_finetune_arithmetic.py \
  --output-dir experiment_records/posthoc/20261025_finetune_arithmetic_acceptance \
  --evaluate-addition
```

The audit verifies matching configurations/manifests/baselines/test pages,
complete metrics, finite objectives,510 images per optimizer step, weighted
loss sums, exact frozen VQ/teacher states, and read-only inference with no
gradient or BN/model changes. Recomputed new-arm addition metrics match their
original records. Representative final reconstruction and adaptation curves
were visually inspected; no training was performed during acceptance.
