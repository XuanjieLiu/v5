# Pending formal experiments

This ledger contains experiments that are intended to run but have not yet been
submitted to SLURM. A queued SLURM job belongs in `ACTIVE_RUNS.md`, not here.
Smoke tests and uncommitted ideas are excluded.

Updated 2026-08-28.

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
