# Pending formal experiments

This ledger contains experiments that are intended to run but have not yet been
submitted to SLURM. A queued SLURM job belongs in `ACTIVE_RUNS.md`, not here.
Smoke tests and uncommitted ideas are excluded.

Updated 2026-12-23. Earlier arithmetic proposals below are historical priorities;
the user currently prioritizes IBI (previously IBP) source controls.

## IBI conditional queue

| Run family | Hypothesis | Status / launch condition |
|---|---|---|
| Audio new-style V3 retained / removed | IBP-H1 | Await accepted mel V3 pretraining, register target data/budget/LR before launch |
| Audio mixed-style reconstruction FT | IBP-H2 | Match the same target notes and optimizer; remove organization without mean-style pooling |
| Reconstruction FT after supervised pretraining | IBP-H3 | 388198 achieved perfect source alignment, with character leakage into style. Check swaps and remove both classification heads for FT. Use epoch 59 as primary, epoch 30 for sensitivity. |
| Matched original / RD-V3 reconstruction OOD FT | IBI-H6 | Authorized2026-11-21: four-age replica plus12 matched FT tasks, moved to ACTIVE; source312731 awaits preflight312730 |
| Reconstruction-pretrained FT / random-init controls | IBP-H4 | 388197 has weak source alignment. Report remapped and probe scores in addition to fixed scores. Random initialization, reversed mask, equal unique-image control and replications remain open |

Details and gates: [canonical IBP plan](directions/RQ6_INDUCTIVE_BIAS_PERSISTENCE.md).
The authorized mel REPO/MEAN source retry298789/298790 completed and was
accepted2026-11-19; neither passes the source gate. See [RQ6](directions/RQ6_INDUCTIVE_BIAS_PERSISTENCE.md).
Its lifecycle is recorded in the [VVI archive](../../variance-versus-invariance/experiment_log/ARCHIVE.md).
R1 source continuations309229/309230 completed10000epochs and were accepted
2026-11-20; neither passes. The user instead authorized image RD-V3 source
students at LR1e-4/3e-4 with the same healthy HEX teacher. Source lifecycle is
in VVI ARCHIVE. Audio target FT remains pending; image RD target FT was
authorized2026-11-21 and has a queued source-age campaign in ACTIVE.
New-content audio and other architectures remain deferred research, not queued jobs.

## Queue

| Priority | Run ID | Direction | Planned comparison | Readiness | Launch condition |
|---:|---|---|---|---|---|
| 1 | `V5-RQ4-MSE-PREDONLY-TRIPLET-R1-S0` | RQ4 | Match the CE arm but use MSE-only prediction direction with no `c` target gradient | config variant needed | Isolate categorical CE geometry from removal of the `c` gradient. |
| 2 | `V5-RQ4-TRIPLET-RECON-ONLY-R1-S0` | RQ4 | Match target-VQ CE's source replay and triplet reconstruction weight `1`, but set every arithmetic loss weight to zero | config variant needed | Run before CE seed replication or any arithmetic-specific claim. |
| 3 | `V5-RQ1-C128-ORACLE-CEILING` | RQ1 | Exact-code and number oracle ceiling for the accepted C128/K26 epoch-165 V3 | analysis entry needed | No training resource is required. |
| 4 | `VVI-RQ1-C96-K26-SEEDS` | RQ1 | C96/K26 boundary test between failed C64 and accepted C128 | VVI config needed | Coordinate in the VVI ledger before submission. |

The matched RQ4 reconstruction-only control completed as
`20260827-1414__agusa_tripletrecon_only_v3w30_r2_frozencb_s0_10k` and is
recorded in `ARCHIVE.md`; it is no longer pending.

## Maintenance Rule

1. Add an experiment only after its hypothesis, comparison, budget, and gate are defined.
2. Keep it here while no scheduler job exists.
3. At `sbatch`, move it to `ACTIVE_RUNS.md` and record job ID, run name, config, and purpose.
4. At completion, move it from Active to `ARCHIVE.md` and record the decisive metrics.
5. A contingent follow-up remains pending until its prerequisite gate is resolved.
