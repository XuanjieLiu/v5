# Active formal V5 runs

Smoke and exploratory runs are excluded.

| Run ID | Started | Slurm job | Direction | Hypothesis | Run name | Status | Purpose |
|---|---|---|---|---|---|---|---|
| V5-RQ4-PRED-A-S0 | 2026-08-10 | `159127` | RQ4 | arithmetic prediction gradients adapt unseen styles | `20260810-0657__agusa_teacherA_pred_only_c128_s0` | running | Teacher-A Pred-only seed-0 control; compare with zero-shot and BiFOA. |
| V5-RQ4-BIFOA-A-S0 | 2026-08-10 | `159128` | RQ4 | target-side `c` gradient adds adaptation value | `20260810-0657__agusa_teacherA_bifoa_c128_tgw025_s0` | running | Teacher-A BiFOA seed-0 main arm with target weight warmup to `.25`. |
