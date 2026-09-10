# V5

V5 studies label-free symbolic addition over perceptual uppercase-letter inputs,
using V3 content representations and ELPIS/S3Plus-style dynamics.

## Start Here

- [EXPERIMENT_SUMMARY.md](EXPERIMENT_SUMMARY.md): canonical research dashboard,
  trusted findings, active runs, and next decisions.
- [research/directions](research/directions): detailed hypotheses, evidence, and
  decision gates for representation, operators, joint training, and AGUSA.
- [research/PENDING_EXPERIMENTS.md](research/PENDING_EXPERIMENTS.md): formal
  experiments planned but not yet submitted to SLURM.
- [operation_manual/README.md](operation_manual/README.md): environment, launch,
  resume, data generation, and artifact commands.
- [operation_manual/CONFIG_REFERENCE.md](operation_manual/CONFIG_REFERENCE.md):
  canonical definition of every V5 config field.
- [operation_manual/PIPELINES.md](operation_manual/PIPELINES.md): train/adapt
  data flow, loss equations, and gradient destinations for every mode.
- [evaluation.md](evaluation.md): metric and visualization semantics.

## Current Priority

Current work is split between mapping-corrected AGUSA/SRJ replications and the
AOST oracle-dose recovery test. See `research/ACTIVE_RUNS.md` for submitted jobs
and `research/PENDING_EXPERIMENTS.md` for approved work not yet launched.

## Stable References

- [ELPIS_CODEMAP.md](ELPIS_CODEMAP.md): upstream ELPIS/S3Plus data, model, loss,
  and evaluation map.
- [V3_CODEMAP.md](V3_CODEMAP.md): upstream V3 model, loss, data, and checkpoint map.
- [V5_INTEGRATION_SKETCH.md](V5_INTEGRATION_SKETCH.md): archived original design sketch.
- [EXPERIMENT_REPORT.md](EXPERIMENT_REPORT.md): archived June 2026 experiment notebook.

Source projects are `../S3Plus/VQ` and `../variance-versus-invariance`. Run
artifacts and checkpoints are intentionally excluded from git; lightweight
evidence is collected under `experiment_records/`.
