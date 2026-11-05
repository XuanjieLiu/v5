# SSCE Acceptance and Joint-Inventory Audit

Date:2026-11-01. Compute job258947, ws-ia RTX5000 Ada. No Python evaluation
ran on the login node. This is an acceptance/visualization audit, not a new
formal training experiment. Canonical interpretation:
[RQ5 H1](../../../research/directions/RQ5_NEW_CONTENT.md#h1-acceptance-2026-11-01).

## Artifacts and Scope

- [comparison.csv](comparison.csv): initial, loss-selected best and final of
  all four replay x V3-loss arms. Recognition/oracle are saved full-test results;
  reconstruction is validation MSE. The audit freshly recomputes calibration
  and validation counts and requires exact agreement with historical outputs.
- [audit.json](audit.json): current mappings, full-test unused codes, EMA
  occupancy, all low-usage validation snapshots, BN probes and disposable EMA
  reset probes. `conditional_style_information_bits` is a post-hoc validation
  diagnostic, mean `I(code;style | true glyph)`, not an optimization target.
- [script](../../../scripts/audit_content_expansion.py): reproducible audit.
  It requires a SLURM allocation and visible CUDA. It writes no checkpoints
  and does not rewrite training metrics, official test summaries or selectors.

All four jobs257916-257919 completed10000 steps and42 metric rows. Each logged
optimizer total equals the new-domain objective plus weighted old objective.
All twelve initial/best/final states reproduce their current calibration
mapping and validation assignments. Model-state snapshots, including BN/VQ
buffers, remain exactly unchanged during normal eval, visualization and BN
probes; no parameter accumulates gradients.

## What the Probes Mean

The BN probe switches ONLY BatchNorm to use batch statistics while disabling
running-stat tracking, on the SAME fixed held-out validation pages. The model
and VQ otherwise remain in evaluation mode. It restores the flags and checks
exact state equality. This exposes a large normalization mismatch in replay
reconstruction, not a new test protocol or proof of a complete fix. Each
domain is probed separately, so batch composition is intentionally known.

The EMA probe is deliberately different: after all read-only checks, it uses
a **disposable in-memory copy of final weights** for8 native image-EMA updates,
with train-mode BN, fixed seed0 training batches and NO optimizer steps. It
records actual low-usage replacement calls. Counts54/27/0/0 for R0V0/R0V1/R1V0/
R1V1 establish that recycling is possible under the current recipe; they are
NOT historical replacement counts during the formal10000-step runs. Mutated
copies are discarded and never saved as checkpoints.

All best/final full joint tests use22/22 atoms. Sparse small-val snapshots
occasionally use fewer; this is not evidence of one persistent dead atom.
The prior confusion plot's last `?` column was an unknown-label bucket, not
an additional code. Updated plots omit it when empty and call it `unmapped`
otherwise.

## Backfilled Figures

Each of the four original run `vis/` directories now has baseline,
`best_step_<step>` and `final_step_00010000` versions of:

| File prefix | What is measured |
|---|---|
|`old_confusion`, `new_confusion`|Current jointly calibrated predicted symbols; not physical code indices|
|`old_reconstruction`, `new_reconstruction`|Fixed per-style pages, original and own-image recon|
|`joint_code_match`|All22 true glyphs vs all22 actual VQ atoms, balanced validation|
|`joint_code_usage`|Old/new image counts for every atom; explicit unused list|
|`joint_reconstruction`|All22 glyphs x8 styles with paired originals/recons|
|`codebook_reconstruction`|All22 atoms directly decoded with one old-page mean style per color|

JSON sidecars retain the sampled pages, fragment positions, current labels and
usage. Atoms0-15 are original slots,16-21 appended slots; neither group is
reserved for any labels. Per-checkpoint mapping is refreshed, not taken from
initialization. Direct atom-decoding style-page choices are fixed, while their
encoded style vectors change with the checkpoint.

Representative replay+V3 final figures:
[joint mapping](../../../runs/20261031-1525__hex_rank2_newcontent_k22_replay1_v3loss1_s0_10k/vis/joint_code_match_final_step_00010000.png),
[joint reconstruction](../../../runs/20261031-1525__hex_rank2_newcontent_k22_replay1_v3loss1_s0_10k/vis/joint_reconstruction_final_step_00010000.png),
[all atoms](../../../runs/20261031-1525__hex_rank2_newcontent_k22_replay1_v3loss1_s0_10k/vis/codebook_reconstruction_final_step_00010000.png).
These large figures remain ignored run artifacts; numeric audit records are
lightweight and versionable.

## Validation

[Compute-node validation log](validation.log): compileall passed for `src/` and
`scripts/`;38 focused tests plus24 subtests passed; the collector refreshed148
run records and all four key-run config/metric copies; research-doc validation
passed20 Markdown files and the150-line dashboard. Shell `git diff --check`
also passed. Representative joint mapping, usage and reconstruction/atom grids
were visually inspected for axes, labels and clipping. No formal jobs remain
active and no training changes were made in this acceptance.
