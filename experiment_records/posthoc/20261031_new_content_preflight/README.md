# SSCE Engineering Preflight

SLURM GPU allocation257891 generated and audited the new A-F pages, prepared
one shared expanded K22 checkpoint, and completed four5-step smokes with the
formal384-image new batches and optional384-image old replay batches.

- 36 unit tests and24 subtests passed, including prior V3 fine-tuning regressions.
- All4608 new page files match their manifest hashes; pages are disjoint across
  train/val/test, with256/64/256 pages per source color.
- Every source tensor and old16 EMA/atom prefix is preserved at expansion.
- Every arm starts with identical calibration and baseline recognition.
- Encoder/decoder gradients are nonzero; VQ parameter gradients are zero and
  EMA atom state moves. All losses are finite and weighted sums match totals.
- Best/latest are reloadable K22/C512 checkpoints. Every evaluation checks
  exact model/BN/VQ state invariance internally.
- New/old confusion and reconstruction grids, loss and health curves render.

[checks.json](checks.json) contains the smoke run paths and final engineering
metrics. These are not formal results. Dataset images and expanded `.pt` stay
outside source control. See [RQ5](../../../research/directions/RQ5_NEW_CONTENT.md)
for the scientific protocol and [config reference](../../../operation_manual/CONFIG_REFERENCE.md)
for operational semantics.
