# V5 research dashboard

Last updated: 2026-08-09

This file is the canonical cross-project decision ledger for V5 addition,
joint V3 training, and arithmetic-guided adaptation. Detailed V3 training
evidence remains in the VVI research ledger and is linked rather than copied.

## Research Contract

- Training is label-free: number, letter, and style metadata may construct data
  and diagnostics, but may not define an optimization target.
- A smoke test establishes engineering validity only. Scientific claims require
  a registered formal run and a decision gate.
- Raw metrics live in `runs/` and `experiment_records/run_manifest.csv`; this
  dashboard records only decision-relevant evidence.
- Status vocabulary: `supported`, `not supported`, `partial`, `engineering only`,
  `running`, and `pending`.

## Question Dashboard

| ID | Research question | Status | Current evidence | Next decision |
|---|---|---|---|---|
| [RQ1](research/directions/RQ1_V3_REPRESENTATION.md) | What V3 representation is a viable symbolic substrate? | partial | C128/K26 passes seed-0 semantic gates; C64/K26 and C64/K52 fail; K104-D4/D8 preserves semantics but not addition | Recompute the oracle ceiling on C128; test C96/K26 and later additional seeds |
| [RQ2](research/directions/RQ2_ADDITION_OPERATOR.md) | Which label-free addition operator and target geometry learn useful dynamics? | partial | Matched C128 Teacher A passes while nearest-VQ Teacher B fails; native D4/D8 observed-alias probes also fail | Design an alias-invariant latent target instead of scaling the same regression |
| [RQ3](research/directions/RQ3_JOINT_TRAINING.md) | Can source-domain joint training improve both V3 symbols and addition? | not supported | Frozen-codebook SSJ does not yield sustained mutual gain; opening the codebook collapses | Stop broad source-joint sweeps; retain directional-gradient code for RQ4 controls |
| [RQ4](research/directions/RQ4_AGUSA.md) | Can frozen arithmetic dynamics adapt V3 to unseen styles? | partial | Teacher A and OOD task gates pass; Teacher B fails and is excluded; no adaptation result exists | Run Teacher-A Pred-only and BiFOA seed-0 |

## Trusted Findings

- The old C512 checkpoint has oracle exact-code accuracy `0.8086` and oracle
  number accuracy `0.9630`; representation ambiguity imposes a measurable
  ceiling, but C128 still needs the same diagnostic.
- VVI C128/K26 macro-best epoch 165 is the accepted AGUSA source: full-test
  macro purity `.8610`, weighted purity/one-to-one `.8479`, all 26 codes active.
- C64/K26 never enters the semantic phase, and C64/K52 later collapses. Under
  the seed-0 protocol, the end-to-end width threshold is in `(64,128]`.
- K104-D4/D8 reaches near-perfect semantic purity, yet registered native
  addition probes reach only about `.048/.091` test number accuracy. Low atom
  dimension alone is therefore insufficient; alias target geometry matters.
- The strongest old C512 Direct VQ-Plus MSE+L1 run reaches about `.403` full-table
  eval number accuracy. A small split can be overfit to `.696`, but held-out
  arithmetic pairs remain weak.
- C128 hard-VQ-CE Teacher A passes the pre-registered gate. Its selected
  `best_1.pt` is step 16500 with eval number `.7662` and exact-code `.6190`.
- Matched C128 nearest-VQ Teacher B fails the same gate: selected number `.3117`
  and exact-code `.2814`, with diagnostic peaks only `.3723/.3506`. This supports
  categorical source-teacher learnability, not categorical adaptation superiority.
- The C128 fixed source mapping reaches OOD test A-U `.4625` and A-Z `.4915`,
  with all 26 codes active. AGUSA therefore has measurable adaptation headroom.
- SSJ with a frozen codebook peaks at eval number `.6017` but falls to `.4719`
  by step 200000, without a convincing sustained one-to-one improvement.
- Allowing prediction-driven codebook updates is a scientific negative:
  codebook drift reaches about `4498`, one-to-one falls to `.32`, and addition
  accuracy reaches zero.
- The separated `c` target gradient is engineering-validated: unit tests and a
  CUDA smoke show the intended gradient isolation with zero plus/codebook drift.
  Its scientific contribution remains pending BiFOA versus Pred-only.

## Active Formal Runs

See [research/ACTIVE_RUNS.md](research/ACTIVE_RUNS.md). Teacher-A Pred-only and
BiFOA seed-0 are running as jobs `159127/159128`.

## Decision Queue

1. Recompute oracle exact-code and number accuracy for C128/K26 epoch 165.
2. Complete Teacher-A Pred-only and BiFOA seed-0 jobs `159127/159128`.
3. Run Recon-only as the next available control.
4. If BiFOA passes the registered effect and retention gates, add seeds 1 and 2
   and run the paired hierarchical bootstrap.
5. In parallel VVI work, test C96/K26 and design an alias-invariant arithmetic target.

## Document Map

- `research/directions/`: hypotheses, decisive evidence, and next gates.
- `research/ACTIVE_RUNS.md`: currently running formal experiments only.
- `research/ARCHIVE.md`: one decision row per completed formal run.
- `EXPERIMENT_REPORT.md`: archived June 2026 chronological notebook.
- `evaluation.md`: metric and visualization definitions only.
- `operation_manual/README.md`: commands, resources, and artifact handling.
- `operation_manual/CONFIG_REFERENCE.md`: canonical config field reference.
- `ELPIS_CODEMAP.md`, `V3_CODEMAP.md`: stable upstream code references.

## Update Rule

Register a hypothesis and gate before a formal run, add it to Active when
submitted, and move it to Archive on completion. Update this dashboard only
when evidence changes a conclusion or the next decision. Never promote smoke
metrics into the trusted findings section.

Run `python scripts/check_research_docs.py` after documentation changes and
`python scripts/collect_run_manifest.py` after a formal run completes.
