# V5

V5 studies label-free symbolic addition over perceptual uppercase-letter inputs,
using V3 content representations and ELPIS/S3Plus-style dynamics.

## Start Here

- [EXPERIMENT_SUMMARY.md](EXPERIMENT_SUMMARY.md): canonical research dashboard,
  trusted findings, active runs, and next decisions.
- [research/directions](research/directions): detailed hypotheses, evidence, and
  decision gates for representation, operators, joint training, AGUSA, and
  [new-content expansion](research/directions/RQ5_NEW_CONTENT.md).
- [research/PENDING_EXPERIMENTS.md](research/PENDING_EXPERIMENTS.md): formal
  experiments planned but not yet submitted to SLURM.
- [operation_manual/README.md](operation_manual/README.md): environment, launch,
  resume, data generation, and artifact commands.
- [operation_manual/CONFIG_REFERENCE.md](operation_manual/CONFIG_REFERENCE.md):
  canonical definition of every V5 config field.
- [operation_manual/PIPELINES.md](operation_manual/PIPELINES.md): train/adapt
  data flow, loss equations, and gradient destinations for every mode.
- [evaluation.md](evaluation.md): metric and visualization semantics.
- [operation_manual/REPORTS.md](operation_manual/REPORTS.md): building,
  validating, packaging, and backing up the local-only HTML reports.

## Current Priority

Current work studies [Inductive Bias Internalization (IBI)](research/directions/RQ6_INDUCTIVE_BIAS_PERSISTENCE.md),
previously IBP. Audio source pretraining still fails its semantic gate after
10000epochs. Two image RD-V3 students now learn from the same healthy HEX
teacher, comparing LR1e-4/3e-4. Source jobs are owned by the
[VVI active ledger](../variance-versus-invariance/experiment_log/ACTIVE_RUNS.md).
OOD fine-tuning, recon-only source controls and new-content audio remain deferred.

## Stable References

- [ELPIS_CODEMAP.md](ELPIS_CODEMAP.md): upstream ELPIS/S3Plus data, model, loss,
  and evaluation map.
- [V3_CODEMAP.md](V3_CODEMAP.md): upstream V3 model, loss, data, and checkpoint map.
- [V5_INTEGRATION_SKETCH.md](V5_INTEGRATION_SKETCH.md): archived original design sketch.
- [EXPERIMENT_REPORT.md](EXPERIMENT_REPORT.md): archived June 2026 experiment notebook.

Source projects are `../S3Plus/VQ` and `../variance-versus-invariance`. Run
artifacts and checkpoints are intentionally excluded from git; lightweight
evidence is collected under `experiment_records/`.
Generated `reports/` contents, including ZIP packages, are also ignored.
Report builders and templates remain in source control; complete report
snapshots are backed up separately as downloaded ZIP files.
