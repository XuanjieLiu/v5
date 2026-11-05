# SSCE Mixed-Forward Acceptance

Reviewed 2026-11-01. Read-only CUDA audit job259160 completed successfully.
Scientific interpretation lives in [RQ5 H2 acceptance](../../../research/directions/RQ5_NEW_CONTENT.md#h2-acceptance-2026-11-01).

## Scope and Provenance

- Formal jobs259048/259049 completed40000 cumulative steps; each continued its
  corresponding replay10k latest for30000 updates. Both selected best37750 by
  NEW validation reconstruction MSE, not recognition.
- [comparison.csv](comparison.csv) contains initial, parent10k, best and final
  scalar results. [audit.json](audit.json) includes mapping changes, collision
  groups, same-page style probes, logged-loss checks and late validation windows.
- Reproducer: [audit_content_mixed_acceptance.py](../../../scripts/audit_content_mixed_acceptance.py).
  Run only inside a SLURM GPU allocation with the xuanjie environment and
  `PYTHONPATH=.` from V5. It asserts SLURM and CUDA availability.

## Protocol

For each state, strict-load its checkpoint; recompute current balanced TRAIN
calibration using16 pages/style/domain; rerun the fixed validation pages. The
fresh mappings, joint counts and recognition exactly reproduce the saved
artifacts. Each22-label calibration/validation table has128 images/label.
The full-test counts and scalar recognition in comparison.csv are read from
the original baseline/best/final summaries, NOT a new full-test inference run.
That test has2048 images/label:32768 old plus12288 new images.

Recognition uses current JOINT calibration majority mapping; calibrated
Hungarian recognition and held-out oracle are explicitly separate columns.
Original code-identity retention is an additional fixed-reference diagnostic.
Since every old image initially uses its glyph's single deterministic atom,
the audit computes exact old test assignment agreement from stored counts.
`preserved_old_slot_labels` counts unchanged current-majority labels among
physical slots0-15; it is NOT the number of old glyphs with unchanged majority
atom, nor a permutation-invariant semantic score.

## Read-Only Style Probe

Hold each image's quantized content fixed and compare pixel MSE for:

1. Its own fragment-style vector.
2. The mean style vector of its actual same-color page.
3. A cyclically shifted style vector from another glyph in that same page.

The probe runs on128 held-out pages per domain, with eval BN, frozen VQ and no
gradients. It preserves every model parameter and buffer exactly. It is not
training, a checkpoint selector, or an alternate official recognition metric.
Large same-color swap sensitivity supports image-specific information in the
style path; it does not by itself quantify how much is glyph identity versus
other rendering variation. Together with code collisions and excellent own
reconstruction, it is evidence against content/style disentanglement.

The audit also verifies parent latest SHA256,122 expected metric rows,30
periodic complete22-code visual bundles per run, nonzero logged encoder/decoder
gradients, zero VQ optimizer gradients and the weighted-loss sum. Existing run
checkpoints, metrics and images are unchanged. No formal job was submitted.
