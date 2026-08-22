# Pending formal experiments

This ledger contains experiments that are intended to run but have not yet been
submitted to SLURM. A queued SLURM job belongs in `ACTIVE_RUNS.md`, not here.
Smoke tests and uncommitted ideas are excluded.

Updated 2026-08-21.

## Queue

| Priority | Run ID | Direction | Planned comparison | Readiness | Launch condition |
|---:|---|---|---|---|---|
| 1 | `V5-RQ4-SRJ-RECONONLY-S0-10K` | RQ4 | Matched source-replay Recon-only versus corrected-mapping SRJ arithmetic arms | ready to configure | Corrected SRJ endpoints are complete; this is now the decisive next run. |
| 2 | `V5-RQ1-C128-ORACLE-CEILING` | RQ1 | Exact-code and number oracle ceiling for the accepted C128/K26 epoch-165 V3 | analysis entry needed | Run after the current GPU batch; no training resource is required. |
| 3 | `VVI-RQ1-C96-K26-SEEDS` | RQ1 | C96/K26 boundary test between failed C64 and accepted C128 | VVI config needed | Coordinate in the VVI ledger after the current V5 GPU queue clears. |

## Maintenance Rule

1. Add an experiment only after its hypothesis, comparison, budget, and gate are defined.
2. Keep it here while no scheduler job exists.
3. At `sbatch`, move it to `ACTIVE_RUNS.md` and record job ID, run name, config, and purpose.
4. At completion, move it from Active to `ARCHIVE.md` and record the decisive metrics.
5. A contingent follow-up remains pending until its prerequisite gate is resolved.
