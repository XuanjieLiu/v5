# All-Content OOD K32 Acceptance Audit

Read-only CUDA SLURM job259588 on ws-l1-018,2026-11-01. No training submitted.
Canonical conclusions: [RQ5 H5 acceptance](../../../research/directions/RQ5_NEW_CONTENT.md#h5-acceptance-2026-11-01).

Reviewed jobs259544/259545:
`20261101-2151__hex_rank2_allcontent_ood_k32_mixed_replay1_v3loss{0,1}_s0_10k`.
Both completed10000 steps with42 metric rows, periodic22x32 matching/usage and
joint/all-atom reconstruction bundles at every1000 steps. Best selection is
NEW validation reconstruction MSE: weight0 step8500, weight1 step10000.

## Reproduction

Inside a CUDA compute allocation with `xuanjie` activated:

```bash
python -m py_compile scripts/audit_content_k32_acceptance.py
python -m pytest tests/test_content_expansion.py tests/test_code_metrics.py -q
python scripts/audit_content_k32_acceptance.py --allcontent-ood
```

22 tests passed. The script strict-loads each initial/best/final state and
recomputes balanced joint TRAIN calibration, validation and full test. Every
saved contingency matrix, recognition and purity reproduces exactly; recon
MSE agrees to1e-5 relative tolerance. Model parameters, VQ state and BN buffers
remain exactly unchanged by evaluation; all parameter gradients remain None.
Dataset manifests still match the generation/preflight hashes. Both domains
contain only the eight OOD colors, with256/64/256 pages per style. Test is45056
images,2048 per label; calibration and evaluated val each have128 per label.
Calibration/test paths are disjoint. Expanded initialization hash and baseline
counts match between arms. No initial-map substitution or test-fitted map is
used for recognition. Hungarian fields stay null because32>22.

## Outputs

- [audit.json](audit.json): all state scores, original-slot identity changes,
  per-style/per-label errors, cross-domain collisions and native EMA reset totals.
- [comparison.csv](comparison.csv): scalar initial/best/final comparison.
- `audit.log`: local ignored command output including all PASS markers.

Recon fields in comparison.csv are validation MSE, not test MSE. The "old"
domain is old CONTENT0-9/a-f in NEW colors, not original-color retention.
Fixed-map/assignment measures compare to the expanded initial model on these
same OOD test pages. Code purity is test-local while majority recognition uses
independent TRAIN calibration; their agreement here does not merge definitions.
EMA totals count repeated replacement events, not distinct dead codes.

Visual inspection: weight0 final joint reconstruction preserves glyphs and all
eight new colors in the displayed examples. Weight1 final new reconstruction
shows pink D assigned to E and rendered as E. These are examples, not a separate
color-fidelity measurement. Scientific interpretation and limitations remain
in RQ5 rather than duplicated here.

SLURM record-validation job259591 passed compilation and all20 research
Markdown checks (dashboard150 lines); manifest refreshed156 runs/91 formal/
102 key records. Both formal runs moved from Active to Archive. No extension.
