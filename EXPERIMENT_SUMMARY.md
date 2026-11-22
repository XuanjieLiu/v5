# V5 research dashboard
Last updated: 2026-11-06
This file is the canonical cross-project decision ledger for V5 addition,
joint V3 training, and arithmetic-guided adaptation. Detailed V3 training
evidence remains in the VVI research ledger and is linked rather than copied.
## Research Contract

- Training is label-free: number, letter, and style metadata may construct data
  and diagnostics, but may not define an optimization target.
- Explicitly registered supervised controls (AOST, IBP-H3) are the
  only exception; their labels must be removed before any joint intervention
  and their results cannot be presented as label-free method performance.
- A smoke test establishes engineering validity only. Scientific claims require
  a registered formal run and a decision gate.
- Raw metrics live in `runs/` and `experiment_records/run_manifest.csv`; this
  dashboard records only decision-relevant evidence.
- Status vocabulary: `supported`, `not supported`, `partial`, `engineering only`,
  `running`, and `pending`.
## Question Dashboard

| ID | Research question | Status | Current evidence | Next decision |
|---|---|---|---|---|
| [RQ6: IBI](research/directions/RQ6_INDUCTIVE_BIAS_PERSISTENCE.md) | Can learned disentangling biases transfer after constraints are removed? | HEX RD source pair complete; four-age matched FT queued | Both RD best/final VAL1:1=1; continuous leakage mismatch remains | Source312731 after preflight312730, then3 tasks per age; audio gate failed |
| [RQ1](research/directions/RQ1_V3_REPRESENTATION.md) | What V3 representation is a viable symbolic substrate? | partial | C128/K26 passes seed-0 semantic gates; C64/K26 and C64/K52 fail; K104-D4/D8 preserves semantics but not addition | Recompute the oracle ceiling on C128; test C96/K26 and later additional seeds |
| [RQ2](research/directions/RQ2_ADDITION_OPERATOR.md) | Which label-free addition operator and target geometry learn useful dynamics? | partial | Matched C128 Teacher A passes while nearest-VQ Teacher B fails; native D4/D8 observed-alias probes also fail | Design an alias-invariant latent target instead of scaling the same regression |
| [RQ3](research/directions/RQ3_JOINT_TRAINING.md) | Can source-domain joint training improve both V3 symbols and addition? | not supported across tested AOST doses | CE `.1` briefly peaks at `.8855` but misses the gate and ends `.5770`; CE `1.0` collapses to 4 codes; `.001/.01` show no delayed gain | Stop dose escalation; investigate gradient-balanced or structurally constrained objectives |
| [RQ4](research/directions/RQ4_AGUSA.md) | Can arithmetic dynamics adapt V3 to unseen styles? | positive frozen-VQ pilot; not general across codebook policy | H21 improves final OOD1.50/4.34 points; [H24](research/directions/RQ4_AGUSA.md#h24-acceptance-2026-10-31) open-VQ no-plus reaches99.521%, but loses old retention; adding plus under open VQ gives no final OOD gain | Replicate paired codebook/arithmetic controls across training seeds; BN-by-HP interaction remains pending |
| [RQ5](research/directions/RQ5_NEW_CONTENT.md) | Can reconstruction learn new glyph classes without V3 loss? | supported K32 replay seed0, including all-new-style H5 | [H3](research/directions/RQ5_NEW_CONTENT.md#h3-acceptance-2026-11-01): new/old100%; [H5](research/directions/RQ5_NEW_CONTENT.md#h5-acceptance-2026-11-01): no-V3-loss final new99.984%/old99.783%, joint purity99.838% versus98.273% with V3 loss; both gates pass. H4 replay0 fails | Keep H5 weight0 reference; replicate seeds and evaluate original-color retention separately. Aliases/remapping persist; H4 EMA-count control pending |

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
- C128 hard-VQ-CE Teacher A passes the pre-registered gate. Its selected
  `best_1.pt` is step 16500 with eval number `.7662` and exact-code `.6190`.
- Direct from-scratch SDJ-VQ+ weighting fails. V3-weight `1/3` peak at only
  `.197/.313` A-Z one-to-one, while arithmetic/V3 encoder gradient ratios spike
  to `389x/2983x`. Hard exact-code accuracy can become spuriously perfect when
  V3 collapses to one atom, so it is not a health metric during symbol formation.
- The V5 exact-health replay completed the same `130000` steps/200 epochs as
  historical VVI but peaks at only `.4181` A-Z one-to-one. Its matched joint arm
  follows the same pre-gate trajectory and collapses after the 10% arithmetic
  cap opens, so neither run answers arithmetic effects on a healthy pretrained V3.
- The healthy pretrained matched pair answers the 1% intervention cleanly.
  V3-only and frozen Teacher-A joint reach final one-to-one `.8696/.8699`; the
  `+.02`-point difference is far below the registered `+2` points. Both keep 26
  active codes, zero codebook drift, and nearly identical addition accuracy.
- AOST fails across CE `.001/.01/.1/1.0`. Low doses show no delayed gain; `.1`
  briefly peaks at one-to-one `.8855` versus the `.8896` gate before ending
  `.5770`; `1.0` collapses to 4 active codes and `.1167`. Perfect operator
  knowledge is therefore insufficient under direct unbalanced CE pressure.
- Matched C128 nearest-VQ Teacher B fails the same gate: selected number `.3117`
  and exact-code `.2814`, with diagnostic peaks only `.3723/.3506`. This supports
  categorical source-teacher learnability, not categorical adaptation superiority.
- The C128 fixed source mapping reaches OOD test A-U `.4625` and A-Z `.4915`,
  with all 26 codes active. AGUSA therefore has measurable adaptation headroom.
- Allowing prediction-driven codebook updates is a scientific negative:
  codebook drift reaches about `4498`, one-to-one falls to `.32`, and addition
  accuracy reaches zero.
- The separated `c` target gradient is engineering-validated: unit tests and a
  CUDA smoke show the intended gradient isolation with zero plus/codebook drift.
- Replacing latent MSE/L1 with target-VQ CE materially improves AGUSA seed-0
  stability: selected/final OOD A-U reaches `.5271/.5113`, versus
  `.5171/.4695` for MSE-only. Final paired CE-minus-MSE improvement is `4.18`
  points with 95% CI `[3.84,4.52]`. Removing L1 alone is null. The CE arm also
  removes the `c` gradient and both arms use triplet reconstruction, so CE
  geometry and arithmetic causality remain unproven until matched MSE Pred-only
  and reconstruction-only weight-1 controls are run.
- Unanchored Teacher-A adaptation fails: Pred-only ends at OOD/seen A-U
  `.1215/.1402`, while BiFOA ends at `.1187/.1188`. BiFOA's encoder drift is
  larger (`5.02%` vs `3.05%`), so the `c` gradient does not rescue this setup.
- The previously reported balanced SRJ-BiFOA near-gate result is mapping
  confounded. At weight 30 `best_1@2000` and weight 100 `best_1@2500`, the S and
  P source atom identities are swapped on source, seen, and OOD evaluations.
  Their fixed-mapping OOD/seen recognition values remain reproducible numbers,
  but cannot be interpreted as pure content adaptation gains.
- Extending the same optimization is contraindicated. At step 10000, weight 100
  falls to OOD/seen A-U `.4575/.7115` and mean codebook atom drift reaches
  `4.82`; the run is overtrained, not undertrained.
- The 100k continuations confirm there is no delayed recovery. Weight 30 ends at
  OOD/seen `.4478/.6524`; weight 100 ends at `.3407/.5955`. Source oracle
  one-to-one remains `.813/.822` while assignment agreement drops to
  `.684/.630`. A direct audit finds only `21/26` and `20/26` source code-majority
  identities unchanged, and `20/26` and `18/26` on OOD test, confirming symbol
  remapping plus semantic loss rather than merely noisy assignments.
- Mapping-corrected SRJ source-weight 100 raises selected OOD-test current A-U
  from `.4625` to `.5185` and oracle A-Z from `.4915` to `.5327`, while seen
  current/oracle improves to `.8673/.8835`. New-style addition rises only from
  `.4238/.3945` to `.4473/.4033` (number/exact) and later fades. The later
  reconstruction-only control shows this is not evidence for arithmetic causality.
- In the matched low-target-weight ablation, label-free selected Pred-only
  `best_1@3000` reaches OOD/seen A-U `.5177/.8762`, improving over zero-shot by
  `5.52/5.30` points with 26 active codes. This clears the zero-shot and
  retention gates, but not yet the missing Recon-only comparison.
- Adding the separated `c` gradient does not help: BiFOA `best_1@2500` reaches
  OOD `.5065`, `1.13` points below Pred-only. By 10k it falls to OOD/seen
  `.4082/.6337`, so H2 is not supported at target weight `.1`.
- OOD self-reconstruction does not improve the selected peak over Pred-only
  (`.5065` vs `.5177`), but it improves every registered 10k stability measure:
  latest OOD/seen `.5045/.8035`, assignment `.7933`, and atom drift `2.53`
  versus Pred-only `.4736/.7437`, `.7485`, and `5.78`.
- Predicted-image reconstruction reaches selected OOD `.5206`, only `.28`
  points above Pred-only and `1.41` above self-reconstruction. Its selected
  addition `.4961/.4453` is essentially tied with Pred-only `.4941/.4414`, so
  operation-conditioned pixel consistency is not independently supported.
- The matched direct-triplet reconstruction control resolves the outstanding
  attribution question. At weight 2, arithmetic-free reconstruction matches
  BiFOA at the selected OOD checkpoint (`.5082/.5074`) and is `5.09` points
  better at step 10000 (`.4924/.4415`). Increasing BiFOA reconstruction from
  weight 1 to 2 also lowers its selected/final OOD result from `.5162/.4703` to
  `.5074/.4415`. Target-domain reconstruction helps, but frozen Teacher-A
  arithmetic adds no demonstrated adaptation benefit in this family.

## Active Formal Runs
IBI source-age replica312731: [active campaign](research/ACTIVE_RUNS.md), waiting for312730 preflight;12 matched FT tasks dispatch on snapshots. RD source pair archived; audio R1 gate failed.

## Decision Queue
0. [IBI](research/directions/RQ6_INDUCTIVE_BIAS_PERSISTENCE.md): evaluate transfer at source ages1/5/20/50 with original FT recipes; source leakage caveats retained. Audio/recon-only controls deferred.
1. RQ5 H5 passes with/without V3 loss; weight0 is the stronger seed0 reference. Next replicate seeds and separately evaluate original colors; current old recognition means old CONTENT in new colors. H4 EMA-count control and fresh mixed K22 remain proposed, not launched.
2. Test constraint specificity and the BN-fixed + old-scale HP interaction. H22.0005 does not improve final stability; none of these pilots establishes source-color preservation. Proposed, not submitted.
3. Recompute oracle exact-code and number accuracy for C128/K26 epoch 165.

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
