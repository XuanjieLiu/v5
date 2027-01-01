# Pending formal experiments

This ledger contains experiments that are intended to run but have not yet been
submitted to SLURM. A queued SLURM job belongs in `ACTIVE_RUNS.md`, not here.
Smoke tests and uncommitted ideas are excluded.

Updated 2027-01-01. Earlier arithmetic proposals below are historical priorities.
The user currently prioritizes IBI (previously IBP) source controls.

## Current IBI priorities

The [timing study](directions/RQ6_INDUCTIVE_BIAS_PERSISTENCE.md#when-does-internalization-emerge)
has ten completed ResNet-18 source trajectories. The
[42-job replication](directions/RQ6_INDUCTIVE_BIAS_PERSISTENCE.md#december-27-final-results) is complete.
The 12 pilot epoch-100 transfers and
[matched BN checks](directions/RQ6_INDUCTIVE_BIAS_PERSISTENCE.md#epoch-100-transfer-results-and-bn-controls) are complete.
Keep all 38 ages per arm protected through downstream review.
The original time course, including 30 replacements, is complete.
The [early F/E grid](ACTIVE_RUNS.md) is still running. At source step 1
only the CHAR swap difference passes the single-age check. The
[January 1 review](directions/RQ6_INDUCTIVE_BIAS_PERSISTENCE.md#january-1-early-review)
leaves onset open in both directions. Complete the step-10 pairs
and check steps 25, 50 and 100, including the 100/250 boundary.

| Priority | Pending study | Prerequisite |
|---|---|---|
| P0 | Controlled bridge counts | Hold data volume and margins fixed after the age comparison |
| P0 | Shared latent and [MPI3D-Real](directions/IBI_MPI3D_REAL_PROTOCOL.md) | Verify the visual factor IDs and disjoint row manifests, then register the source pair |
| P1 | Replicate BN interventions across seeds | Seed 0 passed the frozen-BN control. Test sensitivity to source structure and old-domain recovery across independent pairs. |
| P1 | SmallNORB, ViT, V3 and RD | Compare one change at a time |
| P2 | Natural image attributes, NSynth, pair-based encoders | Establish comparable support and readouts |

## Earlier IBI conditional queue

| Run family | Hypothesis | Status / launch condition |
|---|---|---|
| Audio new-style V3 retained / removed | IBP-H1 | Await accepted mel V3 pretraining, register target data/budget/LR before launch |
| Audio mixed-style reconstruction FT | IBP-H2 | Match the same target notes and optimizer; remove organization without mean-style pooling |
| Label-source checkpoint sensitivity | IBP-H3 | Epoch 59 accepted (404301/404304). Repeat the paired transfer at epoch 30 to check sensitivity to late source training. |
| Matched original / RD-V3 reconstruction OOD FT | IBI-H6 | Authorized2026-11-21: four-age replica plus12 matched FT tasks, moved to ACTIVE; source312731 awaits preflight312730 |
| Random initialization and additional source seeds | IBP-H4 | Seed 0 accepted (404300–404305). Add a random-start control and independent paired source seeds. |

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
