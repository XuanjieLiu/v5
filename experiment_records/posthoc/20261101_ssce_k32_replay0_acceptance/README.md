# K32 No-Replay Acceptance Audit

Read-only SLURM GPU job259429, 2026-11-01. No training was launched by this
acceptance task. Scientific interpretation is canonical in
[RQ5 H4 acceptance](../../../research/directions/RQ5_NEW_CONTENT.md#h4-acceptance-2026-11-01).

## Artifacts

- [audit.json](audit.json): checkpoint scores, error decomposition, per-style
  recognition, code conflicts, replacement counts and matched replay1 deltas.
- [comparison.csv](comparison.csv): initial/best/final scalar metrics.
- [Reproducible script](../../../scripts/audit_content_k32_acceptance.py):
  run with `--replay 0` inside a CUDA SLURM allocation and the `xuanjie` env.

Runs reviewed: jobs259365/259366, prefix `20261101-1838`,
`hex_rank2_newcontent_k32_replay0_v3loss{0,1}_s0_10k`.
Both logs and metrics reach10000; best9750 minimizes NEW validation recon MSE.
SLURM accounting was unavailable during review (sacct database connection
refused); completion is verified from logs, checkpoint steps, summaries and
42 metric rows per run. Neither job remains in squeue.

## Audit Contract

Initial/best/final strict-load and independently recompute joint TRAIN mapping,
validation and full test. Calibration and validation each have128 images per
label; test has2048 per label,45056 total. Calibration/test paths are disjoint.
All saved contingency counts, recognition and purity reproduce exactly; recon
MSE reproduces within1e-5 relative tolerance. Recognition uses CURRENT joint
calibration mapping, never a frozen initial map or test-fit map.

At every state all parameters, BN buffers and VQ state remain exactly unchanged
by evaluation, and all parameter gradients remain None. Both arms have the
same expanded-initial checkpoint hash, initial counts and test page lists as
replay1. Their resolved configs differ from replay1 only in run name and replay
enablement. Logged training uses384 new images and zero old loss; encoder and
decoder gradient norms are positive. All ten periodic joint/codebook visual
bundles exist. Hungarian fields remain null for32 atoms and22 classes.

`new_only_calibration_recognition` is an auxiliary six-class diagnostic fitted
only on NEW TRAIN calibration. It is NOT a replacement for the official joint
mapping: recalibrating domains separately would hide old/new code collisions.
Cross-domain code counts and wrong-label destinations use the full test.
Native EMA event totals sum repeated replacement events, not distinct slots.

Follow-up SLURM validation job259434 on ws-l1-001 passed20 content-expansion
and code-metric tests, Python compilation and all20 research Markdown checks
(dashboard150 lines). Manifest refreshed:154 runs,89 formal,100 key; lightweight
records now include completed best/final metrics for both no-replay arms.

See the canonical acceptance for best/final tables, gates and the EMA count-
scale confound. The audit changes neither experimental configs nor objectives.
