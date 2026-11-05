# SSCE K32 Engineering Preflight

SLURM GPU job259187 passed on2026-11-01. This is engineering validation,
not scientific evidence of improved new-content learning.

- Static compilation and the complete test suite:146 passed,24 subtests passed.
- [GPU preflight script](../../../scripts/check_content_k32.py) prepared one
  shared K32 checkpoint from original RANK2 epoch59 and16 unlabeled new-train
  KMeans centroids. Every old16 atom/EMA prefix and other source tensor is exact.
- Both V3-loss0/1 arms ran10 updates through the full training entrypoint at
  formal768-image mixed batches, with reduced balanced eval pools only.
- Encoder/decoder gradients nonzero, VQ optimizer gradients zero, image EMA
  moves the codebook. Baseline/best/final evaluation preserves all model/BN/VQ
  state. Both arms share the same initial assignments and expansion SHA256.
- Latest/best checkpoints, CSV/JSONL, losses, recognition/purity curves and
  all32-code visual bundles were generated. Overcomplete Hungarian fields
  are null/blank, never substituted with a different numeric metric.
- Temporary smoke checkpoints were removed with their temporary directories;
  only lightweight metrics/configs and representative figures are retained.

[checks.json](checks.json) records assertions and final smoke metrics. Subfolders
`v3loss0/` and `v3loss1/` hold copied smoke artifacts. The small eval pool is NOT
the formal calibration/test pool; do not compare its scores to formal runs.

Actual EMA resets are observed via the native replacement mask, without
altering threshold, sampling or update order. Formal records follow
[RQ5 H3](../../../research/directions/RQ5_NEW_CONTENT.md#h3-overcomplete-k32-replay-factorial-2026-11-01).
