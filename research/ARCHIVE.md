# Completed formal V5 runs

This table stores one decision-level row per formal run. Detailed metrics remain
in `experiment_records/run_manifest.csv` and the run's lightweight record.

| Run ID | Completed | Direction | State | Run name | Selected checkpoint | Core evidence | Conclusion |
|---|---|---|---|---|---|---|---|
| V5-RQ2-DVQ-C512-S0 | 2026-06-26 | RQ2 | completed; partial | `20260626-1344__dvq_l1_h4096x4_lr3e4_50k` | best number step 23000 | eval number `.4026`, exact-code `.3680`; final number `.3853` | Direct nearest-VQ MSE+L1 learns partially in C512 but remains below categorical CE. |
| V5-RQ2-HARDCE-C512-S0 | 2026-06-22 | RQ2 | completed; supported teacher family | `lf_vq_ce_hard_lr3e5_from5k_to6k_20260622` | best exact-code step 5250 | eval number `.6580`, exact-code `.5931` | Hard target-VQ CE is a strong label-free categorical objective. |
| V5-RQ3-SSJ-FROZENCB-S0 | 2026-06-29 | RQ3 | completed; not supported | `20260628-0743__ssj_vq_plus_h4096x4_lr3e4_msel1_v3w30_frozencb_30k` | diagnostic peak step 89000; final step 200000 | peak eval number `.6017`; final `.4719`; final one-to-one `.8843` | Longer source-domain joint training does not provide sustained mutual improvement. |
| V5-RQ3-SSJ-OPENCB-S0 | 2026-06-29 | RQ3 | completed; scientific negative | `20260628-1927__ssj_vq_plus_h4096x4_lr3e4_msel1_v3w30_open_cb_100k` | final step 100000 | codebook drift `4498.25`; one-to-one `.3195`; eval number/code `0` | Prediction-driven EMA updates destroy the source dictionary. |
| V5-RQ2-NATIVE-D4-S0 | 2026-08-07 | RQ2 | completed; addition negative | `20260807-1502__VVI-RQ13-K104-D4-NATIVE-PROBE-S0` | final step 20000 | test-style number `.0476`; exact-code `.0130` | Semantically healthy native D4 aliases do not make the observed-alias regression target learnable. |
| V5-RQ2-NATIVE-D8-S0 | 2026-08-07 | RQ2 | completed; addition negative | `20260807-1502__VVI-RQ13-K104-D8-NATIVE-PROBE-S0` | final step 20000 | test-style number `.0909`; exact-code `.0346` | D8 also fails, so dimensionality alone is not the bottleneck. |
| V5-RQ4-TEACHER-A-S0 | 2026-08-09 | RQ4 | completed; gate passed | `20260809-1744__agusa_c128_k26_hardce_teacher_20k` | `best_1.pt`, step 16500 | eval loss `1.0481`; number `.7662`; exact-code `.6190` | C128 hard-VQ-CE Teacher A qualifies for AGUSA adaptation. |
| V5-RQ4-ZEROSHOT-S0 | 2026-08-09 | RQ4 | completed; task gate passed | `20260809-2027__agusa_c128_ood_zero_shot_s0` | no checkpoint; evaluation only | OOD test A-U `.4625`, A-Z `.4915`; seen A-U `.8232`; all 26 codes active | The unseen-style task has both a real domain gap and sufficient adaptation headroom. |
| V5-RQ2-TEACHER-B-S0 | 2026-08-10 | RQ2 | completed; gate failed | `20260809-2027__agusa_c128_k26_nearestvq_teacherB_20k` | `best_1.pt`, step 18000 | selected number `.3117`, exact-code `.2814`; peak number `.3723`; peak exact-code `.3506`; final number `.2987` | Matched 128D nearest-VQ regression is substantially less learnable than hard-VQ-CE on this source and does not qualify for AGUSA. |
