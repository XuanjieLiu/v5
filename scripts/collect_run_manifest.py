from __future__ import annotations

import csv
import json
import math
import shutil
from pathlib import Path

import yaml


ROOT = Path(__file__).resolve().parents[1]
RUNS_DIR = ROOT / "runs"
RECORDS_DIR = ROOT / "experiment_records"
KEY_RUNS_DIR = RECORDS_DIR / "key_runs"
MANIFEST_PATH = RECORDS_DIR / "run_manifest.csv"
RESEARCH_DIR = ROOT / "research"


KEY_RUN_NOTES = {
    "20261101-2151__hex_rank2_allcontent_ood_k32_mixed_replay1_v3loss0_s0_10k": "RQ5 H5 accepted10k job259544: best8500/final new .999919/.999837, old .996674/.997833, joint purity .997559/.998380. Final73 errors/45056,32 active/MLCCR1; recon .007266/.009923. All-new-style fine-tuning succeeds without V3 loss; original-prefix identity13/16, aliases remain. Reset21455 events. GPU audit259588 reproduces full test;22 tests pass. Old means old content in NEW colors. Gate passed, no extension.",
    "20261101-2151__hex_rank2_allcontent_ood_k32_mixed_replay1_v3loss1_s0_10k": "RQ5 H5 accepted10k job259545: best=final10000, new .991943, old .979279, joint purity .982733;778 errors including596 pink, all99 new errors pink D;32 active/MLCCR1. Recon .007288/.011624; reset18484 events, original-prefix identities2/16. Logged V3 terms zero from250. Gate passes but no V3-loss benefit; audit259588, no extension. Original-color retention unmeasured.",
    "20261101-1838__hex_rank2_newcontent_k32_replay0_v3loss0_s0_10k": "RQ5 H4 accepted10k job259365: best9750/final new .692139/.679362, old .461334/.291931, joint purity .525191/.398659. New-only purity1, final recon .005324/.518532,31 active. Old labels genuinely merge; resets169869 including87625 old-slot events,8.50x replay1. Removing replay halves EMA count scale. Audit259429 reproduces full test with fresh joint calibration/no state drift. Joint gate failed, no extension.",
    "20261101-1838__hex_rank2_newcontent_k32_replay0_v3loss1_s0_10k": "RQ5 H4 accepted10k job259366: best9750/final new .760173/.599284, old .484314/.464874, joint purity .559548/.501531. New-only purity1, final recon .010720/.509913,32 active. Resets172861 including84814 old-slot events,12.87x replay1. V3 loss does not rescue old/joint inventory; EMA-count confound prevents pure replay-causality claim. Audit259429, joint gate failed, no extension.",
    "20261101-1634__hex_rank2_newcontent_k32_mixed_replay1_v3loss0_s0_10k": "RQ5 H3 accepted10k job259191: best=final10000, new/old current-majority recognition and joint purity1.0, zero errors/45056 full-test images;32 active, MLCCR22=1. Recon new/old .006083/.009028. Old assignment .68747, original-slot identities11/16; new6 uses14 pure atoms. Native EMA resets19993, including3313 old-slot events. Full-test GPU audit259356; overcomplete gate passed, no extension.",
    "20261101-1634__hex_rank2_newcontent_k32_mixed_replay1_v3loss1_s0_10k": "RQ5 H3 accepted10k job259192: best9500/final new1/1, old .996155/.997040, joint purity .997203/.997847.32 active, MLCCR22=1;97 final old errors, no new errors. Final recon .011177/.018915. Old assignment .130707, original-slot identities2/16; resets13432 including5970 old-slot events. Joint gate passes but no incremental V3-loss benefit; audit259356, no extension.",
    "20261101-1224__hex_rank2_newcontent_k22_mixed_replay1_v3loss0_s0_cont40k": "RQ5 H2 accepted40k job259048: best37750 new/old .796956/.686920, final .751058/.693573; joint oracle .664307/.664284. Mixed-forward continuation improves recon strongly and joint oracle8.867pp versus parent, but old-only oracle .690186 and original-slot majority identities7/16. All22 active; same-color style swap raises best old MSE47x. Read-only audit259160; gate failed, no extension.",
    "20261101-1224__hex_rank2_newcontent_k22_mixed_replay1_v3loss1_s0_cont40k": "RQ5 H2 accepted40k job259049: best37750 new/old .878255/.733582, final .878174/.733582; joint oracle .683638/.683616. Old-only oracle .733582; original-slot majority identities3/16, all22 active. All121 logged continuation V3-loss batches zero; best old style-swap MSE36x. Joint oracle5.116pp below parent despite strong reconstruction; gate failed, audit259160, no extension.",
    "20261031-1525__hex_rank2_newcontent_k22_replay0_v3loss0_s0_10k": "RQ5 SSCE R0V0 accepted10k job257916: best=final10000, current-majority new/old .649821/.372345, joint oracle .384366. Strong new reconstruction but old forgetting/code aliases; all22 full-test atoms active. Disposable EMA probe shows recycling. Joint gate failed; audit258947, no extension.",
    "20261031-1525__hex_rank2_newcontent_k22_replay0_v3loss1_s0_10k": "RQ5 SSCE R0V1 accepted10k job257917: best9250 new/old .556234/.332550, final .694092/.395935; joint oracle .308527/.408181. All22 full-test atoms active; logged V3 hinge losses saturate by500. Joint gate failed; no extension.",
    "20261031-1525__hex_rank2_newcontent_k22_replay1_v3loss0_s0_10k": "RQ5 SSCE R1V0 accepted10k job257918: best8750 new/old .592936/.649536, final .459880/.684662; joint oracle .593262/.575617. Shared model/two forwards; large BN reconstruction discrepancy, content still degraded under batch-stat probe. All22 active; joint gate failed.",
    "20261031-1525__hex_rank2_newcontent_k22_replay1_v3loss1_s0_10k": "RQ5 SSCE R1V1 accepted10k job257919: best250 new/old .545980/.816467, final .415365/.885803; joint oracle .742698/.734775. All22 full-test codes active despite selected small-val q10 unused. Best old retention but inadequate new mapping and BN mismatch; joint gate failed.",
    "20261031-1118__hex_rank2_v3only_1ppstyle_sub1_opencb_s0_10k": "RQ4 H24 accepted10k job257648: best500/final OOD .994537/.995209, old .928706/.913562. Image-only EMA versus frozen-VQ H20 improves final OOD4.504pp but costs1.369 old points;16 active codes, final MLCCR15/16, atom mean L2 drift4.069. Fails retention/MLCCR gates, not global collapse; no extension.",
    "20261031-1118__hex_rank2_finetune_codeRecon_1ppstyle_sub1_addw0049_opencb_s0_10k": "RQ4 H24 accepted10k job257649: best500/final OOD .997009/.994934, old .939481/.920906. Versus frozen-VQ H21: selected OOD/old +.449/+1.725pp, final old -1.666pp. Versus open no-plus: final OOD -.027pp/old +.734pp.16 codes, final MLCCR1, atom mean L2 drift3.783, exact frozen plus, LMCA135/136. No independent final OOD benefit or full gate pass; no extension.",
    "20261025-2241__hex_rank2_finetune_codeRecon_1ppstyle_sub0_addw0005_s0_10k": "RQ4 H22 accepted10k: best500/final OOD .982880/.986694, old .980125/.970356. Weak.0005 versus.0049 improves selected old .449pp but worsens final OOD/old .763/.911pp;16 codes/exact teacher-VQ freeze. Job247550. Early tradeoff only; no extension.",
    "20261025-2241__hex_rank2_finetune_codeRecon_1ppstyle_sub1_addw0005_s0_10k": "RQ4 H22 accepted10k: best500/final OOD .991943/.936951, old .932112/.912906. Selected old +.988pp versus.0049, final OOD -5.664pp. Code13/14 both majority5; no source-majority a; final LMCA117/136, OOD oracle .973450.16 codes, exact teacher/VQ freeze. Job247551; late mapping ambiguity, no extension.",
    "20261025-2241__hex_rank2_v3only_ood_randomtriplet_struct0_bnfixed_bs170_s0_10k": "RQ4 H23 accepted10k: best=final OOD/old .965088/.9998875, exact source BN/VQ buffers,16 codes/MLCCR1. No arithmetic. BN freezing reduces OOD3.488pp but preserves old content; source recon .125051 still shows old-color forgetting. Job247552; does not reproduce historical collapse.",
    "20261025-2241__hex_rank2_v3only_ood_randomtriplet_struct0_oldhp_lr3e6_r3_bs170_s0_10k": "RQ4 H23 accepted10k: best=final OOD/old .994537/.979081, OOD/source recon .014383/.106689. LR3e-6/decay0/recon3, BN updates, no arithmetic;16 codes/final MLCCR1/exact VQ. Job247553. Old-scale HP alone does not recreate collapse; BN-by-HP interaction pending.",
    "20261025-1110__hex_rank2_finetune_codeRecon_1ppstyle_sub0_addw0049_s0_10k": "RQ4 H21 accepted10k, final pilot gate passed: best500/final OOD .990906/.994324, seen .975638/.979469. Matched final OOD +1.498 points, seen +.709; selected seen -1.133. Frozen codeRecon MSE.0049 both directions, matched original BN/LR/data/V3-only selection;16 codes, zero teacher/VQ drift, source identities retained. Audit247023; job246943. Old-color forgetting persists; replicate optimization seeds, no extension.",
    "20261025-1110__hex_rank2_finetune_codeRecon_1ppstyle_sub1_addw0049_s0_10k": "RQ4 H21 accepted10k, final pilot gate passed: best500/final OOD .992523/.993591, seen .922231/.937569. Matched final OOD +4.343 points, seen +1.031; selected seen -1.501. Final5/a errors1601->40, LMCA101/136->136/136;16 codes/no identity swap/exact teacher and VQ. Shared MSE.0049, original BN/LR/V3-only selector. Audit247023; job246944. Positive controlled pilot, not multiple training seeds.",
    "20261025-1000__hex_rank2_v3only_ood_randomtriplet_struct0_1ppstyle_sub1_bs170_s0_10k": "RQ4 H20 accepted10k: subset seed1, training seed0; best500/final OOD .990814/.950165, pink .948730/.929932, seen .937238/.927256;16 codes/exact VQ drift0, final5/a code identity swap;1601/1633 final errors are5<->a. Selected pink improves but source retention/late stability worsen versus subset0. Matched artifact audit246929, job246905; no extension.",
    "20261024-2136__hex_rank2_v3only_ood_randomtriplet_struct0_1ppstyle_bs170_s0_10k": "RQ4 H19 accepted10k: best500/final OOD .971588/.979340 (931/677 errors), seen .986969/.972375;1 image/cell,128 images; pink632/677 final errors;16 codes/MLCCR16=1/exact VQ drift0. Same-test artifact audit246532. Reconstruction overfits, source forgetting persists; below99% target but no collapse. Known-class adaptation, not novel-class one-shot.",
    "20261024-2023__hex_rank2_v3only_ood_randomtriplet_struct0_4ppstyle_bs170_s0_10k": "RQ4 H18 accepted10k: best7500/final OOD .995270/.998260 (155/57 errors), seen .982194/.989763;4 images/cell,512 images, unchanged val/test; full read-only CUDA reeval246463 matches exactly, no gradient/BN/model updates or exact pixel overlap. Old-color forgetting remains.",
    "20261023-1040__hex_rank2_v3only_ood_randomtriplet_struct0_16ppstyle_bs170_s0_10k": "RQ4 H17 accepted10k: best=final10000, OOD/seen .999603/.988494,13 OOD errors;16 pages/style (128 pages/2048 images), identical H16 val/test verified; exact VQ drift0. Near-ceiling sample efficiency, not smaller-data superiority; old-color forgetting remains.",
    "20261021-1730__hex_rank2_v3only_ood_randomtriplet_struct0_bs170_s0_10k": "RQ4 H16 accepted10k: best9750 OOD/seen .999878/.987294, final .999969/.992294;16 codes/MLCCR1/exact frozen VQ, old-color forgetting. H23 single BN/optimization-bundle controls accepted2026-10-26; their interaction and fully matched old-arithmetic attribution remain pending.",
    "20261021-1009__hex_rank2_v3only_ood_triplet_struct1_bs170_s0_10k": "RQ4 H15 accepted10k: selected7250 OOD/seen .184906/.187500, final .187500/.187438; encoder collapse to3 codes despite exact frozen VQ. Structure1 on arithmetic triplets, batch170.",
    "20261021-1009__hex_rank2_v3only_ood_triplet_struct0_bs170_s0_10k": "RQ4 H15 accepted10k: selected9500 OOD/seen .999908/.990363, final1/.993769; 16 codes/MLCCR1/VQ drift0. Strong recon-only adaptation but source color forgetting persists.",
    "20261021-0813__hex_rank2_v3only_ood_mean_s0_10k": "RQ4 H14 accepted10k: V3-only mean; best@6000 OOD/seen .998840/.981175, final .999664/.977619; strong new-color adaptation with source-color forgetting; frozen VQ, no teacher/replay/rank loss.",
    "20261021-0813__hex_rank2_v3only_ood_fragment_s0_10k": "RQ4 H14 accepted10k: V3-only fragment, same RANK2 source; best@8000 OOD/seen .999756/.980244, final .999603/.983019; substantial source-color forgetting remains; frozen VQ, no teacher/replay.",
    "20261019-0754__hex_rank2_codeRecon_adapt_noreplay_addw001_tgw1_recon3_s0_20k": "RQ4 H13 accepted20k: best1000 OOD/seen .875244/.933613, final .196442/.267313; late encoder collapse to6 active codes despite exact frozen VQ and BN buffers. Removing replay alone does not rescue the old low-LR arithmetic recipe.",
    "20261017-1455__hex_rank2_codeRecon_adapt_v3w30_addw001_tgw1_recon3_s0_20k": "RQ4 H12 A: fresh RANK2 adaptation, triplet recon3, encoder/decoder LR3e-6, frozen teacher/VQ, source replay30, 20k.",
    "20261017-1455__hex_rank2_codeRecon_adapt_v3w30_addw001_tgw1_recon3_declr1e5_s0_20k": "RQ4 H12 B: matched recon3, decoder LR1e-5 only; encoder LR3e-6, frozen teacher/VQ, 20k.",
    "20261010-1014__hex_rank2_codeRecon_adapt_v3w30_addw001_tgw1_recon1_s0_10k": "RANK2 native codeRecon adaptation, frozen teacher/VQ; both MSE directions, triplet recon1, source replay30, 10k.",
    "20261010-1014__hex_rank2_codeRecon_adapt_v3w30_addw001_tgw1_recon1_tripletv3s01_s0_10k": "Matched RANK2 codeRecon adaptation; adds only triplet content/style/sample/fragment structure .1.",
    "20261008-2208__hex_k16_mean_rank2_codeRecon_h2048x3_bs64_s0_20k": "Frozen C512/K16 MEAN-RANK2 macro-best epoch59, native codeRecon2048x3, batch64/drop-last, 20k.",
    "20261008-2208__hex_k16_mean_rank4_codeRecon_h2048x3_bs64_s0_20k": "Matched MEAN-RANK4 macro-best epoch58 native codeRecon2048x3, batch64/drop-last, 20k.",
    "20261002-1635__hex_k16_repo_projCodeRecon_d8_h512x2_bs64_drop_last_s0_20k": "REPO projCodeRecon d8/512x2, fresh 20k, fixed batch64 and drop_last; unchanged objective.",
    "20261002-1635__hex_k16_repo_mean_projCodeRecon_d8_h512x2_bs64_drop_last_s0_20k": "REPO-MEAN matched projCodeRecon batch64/drop_last repeat, fresh 20k.",
    "20261002-1333__hex_k16_repo_projCodeRecon_d8_h512x2_s0_20k": "Fixed Gaussian projected-VQ d8/512x2 REPO operator, 20k.",
    "20261002-1333__hex_k16_repo_mean_projCodeRecon_d8_h512x2_s0_20k": "Matched fixed Gaussian projected-VQ d8/512x2 REPO-MEAN operator, 20k.",
    "lf_direct_vq_plus_mse_ste_5000_20260622": "Direct VQ-Plus full-table baseline.",
    "dvq_fixed_ratio01_h2048x3_c01_lr1e4_5000_20260623": "Direct VQ-Plus small-split overfit, 2048x3.",
    "dvq_fixed_ratio01_h4096x4_c01_lr1e4_5000_20260623": "Direct VQ-Plus small-split overfit, 4096x4; train target reached.",
    "dvq_fixed_ratio03_h2048x3_c01_lr1e4_5000_20260623": "Direct VQ-Plus 30 percent split capacity screen, 2048x3.",
    "dvq_fixed_ratio03_h4096x4_c01_lr1e4_5000_20260623": "Direct VQ-Plus 30 percent split capacity screen, 4096x4.",
    "dvq_fixed_expcommit_c0_lr1e4_3000_20260623": "Direct VQ-Plus explicit commit sweep.",
    "dvq_fixed_expcommit_c001_lr1e4_3000_20260623": "Direct VQ-Plus explicit commit sweep.",
    "dvq_fixed_expcommit_c003_lr1e4_3000_20260623": "Direct VQ-Plus explicit commit sweep.",
    "dvq_fixed_expcommit_c01_lr1e4_3000_20260623": "Direct VQ-Plus explicit commit sweep.",
    "dvq_fixed_expcommit_c0_lr3e4_3000_20260623": "Direct VQ-Plus explicit commit/LR sweep.",
    "dvq_fixed_raw1_vq0_c0_lr1e4_3000_20260623": "Direct VQ-Plus raw-target sweep.",
    "dvq_fixed_raw1_vq1_c0_lr1e4_3000_20260623": "Direct VQ-Plus raw-target sweep.",
    "dvq_fixed_raw1_vq0_c01_lr1e4_3000_20260623": "Direct VQ-Plus raw-target/commit sweep.",
    "dvq_fixed_raw1_vq1_c01_lr1e4_3000_20260623": "Direct VQ-Plus raw-target/commit sweep.",
    "dvq_fixed_raw1_vq0_c0_lr3e4_3000_20260623": "Direct VQ-Plus raw-target/LR sweep.",
    "lf_vq_ce_hard_200_20260621": "Hard target-image VQ CE 200-step screen.",
    "lf_vq_ce_soft_200_20260621": "Soft target-image VQ CE 200-step screen.",
    "lf_vq_ce_hard_1000_20260621": "Hard target-image VQ CE 1000-step run.",
    "lf_vq_ce_hard_resume5k_20260621": "Hard target-image VQ CE 5000-step best number run.",
    "lf_vq_ce_hard_lr3e5_from5k_to6k_20260622": "Hard target-image VQ CE lower-LR continuation.",
    "lf_vq_ce_hard_big_2000_20260622": "Hard target-image VQ CE bigger plus-net screen.",
    "lf_pca_d2_mse_ste_200_20260621": "PCA d=2 MSE+STE screen.",
    "lf_pca_d4_mse_ste_200_20260621": "PCA d=4 MSE+STE screen.",
    "lf_pca_d8_mse_ste_200_20260621": "PCA d=8 MSE+STE screen.",
    "lf_learned_d2_recon_mse_ste_200_20260621": "Learned projector d=2 recon+MSE+STE screen.",
    "lf_learned_d4_recon_mse_ste_200_20260621": "Learned projector d=4 recon+MSE+STE screen.",
    "lf_learned_d8_recon_mse_ste_200_20260621": "Learned projector d=8 recon+MSE+STE screen.",
    "20260626-1344__dvq_l1_h4096x4_lr3e4_50k": "Formal C512 Direct VQ-Plus MSE+L1 evidence.",
    "20260628-0743__ssj_vq_plus_h4096x4_lr3e4_msel1_v3w30_frozencb_30k": "Formal frozen-codebook SSJ evidence.",
    "20260628-1927__ssj_vq_plus_h4096x4_lr3e4_msel1_v3w30_open_cb_100k": "Formal open-codebook SSJ negative.",
    "20260807-1502__VVI-RQ13-K104-D4-NATIVE-PROBE-S0": "Formal K104 native-D4 addition probe.",
    "20260807-1502__VVI-RQ13-K104-D8-NATIVE-PROBE-S0": "Formal K104 native-D8 addition probe.",
    "20260809-1744__agusa_c128_k26_hardce_teacher_20k": "Formal AGUSA categorical Teacher A; gate passed.",
    "20260809-2027__agusa_c128_ood_zero_shot_s0": "Formal AGUSA OOD zero-shot baseline; task gate passed.",
    "20260809-2027__agusa_c128_k26_nearestvq_teacherB_20k": "Formal matched nearest-VQ Teacher B; gate failed.",
    "20260810-0657__agusa_teacherA_pred_only_c128_s0": "Formal unanchored AGUSA Pred-only negative.",
    "20260810-0657__agusa_teacherA_bifoa_c128_tgw025_s0": "Formal unanchored AGUSA BiFOA negative.",
    "20260810-1118__srj_bifoa_fullv3_v3w30_teacherA_s0": "Stopped SRJ-BiFOA source-weight-30 balance diagnostic.",
    "20260810-1118__srj_bifoa_fullv3_v3w100_teacherA_s0": "Stopped SRJ-BiFOA source-weight-100 balance diagnostic.",
    "20260810-1127__srj_bifoa_fullv3_v3w30_addw001_teacherA_s0": "Formal balanced SRJ-BiFOA source-weight-30 run.",
    "20260810-1127__srj_bifoa_fullv3_v3w100_addw001_teacherA_s0": "Formal balanced SRJ-BiFOA source-weight-100 run.",
    "20260810-2150__agusa_srj_predonly_v3w100_addw001_s0_10k": "Formal matched SRJ Pred-only c-gradient ablation arm.",
    "20260810-2150__agusa_srj_bifoa_v3w100_addw001_tgw01_s0_10k": "Formal matched SRJ-BiFOA target-weight-0.1 ablation arm.",
    "20260811-0738__agusa_srj_pred_selfrecon_v3w100_addw001_r1_s0_10k": "Formal AGUSA Pred-only plus OOD self-reconstruction arm.",
    "20260811-0738__agusa_srj_pred_predimgrecon_v3w100_addw001_r1_s0_10k": "Formal AGUSA Pred-only plus predicted-image reconstruction arm.",
    "20260811-1425__rq3_c128_k26_hardce_h2048x2_s0_20k": "Formal RQ3 C128/K26 hard-CE 2048x2 capacity screen; gate passed.",
    "20260811-1425__rq3_c128_k26_hardce_h1024x2_s0_20k": "Formal RQ3 C128/K26 hard-CE 1024x2 capacity screen; smallest qualified operator.",
    "20260812-1953__rq3_sdj_c128_k26_h1024x2_v3w1_s0_200e": "Formal RQ3 SDJ-VQ+ static V3-weight-1 failure.",
    "20260812-1953__rq3_sdj_c128_k26_h1024x2_v3w3_s0_200e": "Formal RQ3 SDJ-VQ+ static V3-weight-3 failure.",
    "20260813-0949__rq3_sdj_c128_k26_h1024x2_encscale0_health_s0_200e": "Formal RQ3 strict V3 health control with zero arithmetic encoder gradient.",
    "20260813-0954__rq3_sdj_c128_k26_h1024x2_encscale001_s0_200e": "Formal RQ3 weak joint arm with 0.001 arithmetic encoder gradient scale.",
    "20260815-2103__rq3_pretrained_v3only_c128_s0_10k": "Formal RQ3 healthy pretrained V3-only continuation control.",
    "20260815-2103__rq3_pretrained_teacherA_frozen_cap001_c128_s0_10k": "Formal RQ3 frozen Teacher-A 1-percent encoder-gradient intervention; stable but no added representation gain.",
    "20260820-2230__aost_c128_k26_hungarian_oracle_teacher_h2048x3_s0": "Formal AOST supervised oracle teacher; CATA gate passed at step 6000.",
    "20260820-2230__aost_teacherA_v3w100_ce001_s0_10k": "Formal AOST matched ordinary Teacher-A joint arm.",
    "20260820-2230__aost_oracle_v3w100_ce001_s0_10k": "Formal AOST HCFO-JT oracle arm at CE weight 0.01.",
    "20260820-2230__aost_oracle_v3w100_ce0001_s0_10k": "Formal AOST HCFO-JT weak oracle arm at CE weight 0.001.",
    "20260930-1949__hex_k16_repo_codeRecon_h2048x3_s0_20k": "Matched corrected HEX REPO codeRecon (quantized MSE + commitment) operator screen.",
    "20260930-1949__hex_k16_repo_mean_codeRecon_h2048x3_s0_20k": "Matched corrected HEX REPO-MEAN codeRecon operator screen.",
    "20260924-1231__hex_k16_repo_hardce_h2048x3_s0_20k": "Corrected HEX REPO perfect hard-CE teacher.",
    "20260924-1231__hex_k16_repo_mean_hardce_h2048x3_s0_20k": "Corrected HEX page-mean near-perfect hard-CE teacher.",
    "20260924-1943__hex_agusa_repo_pred_targetvqce_v3w30_ce001_tripletrecon_r1_s0_10k": "Corrected HEX AGUSA seed-0 combined treatment; OOD recognition improved 5.64 points.",
}


FIELDS = [
    "run_name",
    "run_type",
    "run_class",
    "adaptation_mode",
    "best_new_content_accuracy",
    "final_new_content_accuracy",
    "best_old_content_accuracy",
    "final_old_content_accuracy",
    "best_joint_content_oracle",
    "final_joint_content_oracle",
    "content_codebook_size",
    "best_new_content_purity",
    "final_new_content_purity",
    "best_old_content_purity",
    "final_old_content_purity",
    "best_joint_content_purity",
    "final_joint_content_purity",
    "best_joint_content_recognition",
    "final_joint_content_recognition",
    "source_replay_enabled",
    "v3_adaptation_scope",
    "source_v3_loss_weight",
    "ood_self_recon_loss_weight",
    "predicted_image_recon_loss_weight",
    "train_plus_during_adaptation",
    "source_update_codebook",
    "ood_update_codebook",
    "is_key_run",
    "note",
    "config_path",
    "metrics_path",
    "summary_path",
    "source_v3_checkpoint",
    "source_plus_checkpoint",
    "v3_init_mode",
    "v3_loss_weight",
    "addition_supervision_mode",
    "canonical_code_mapping_path",
    "target_vq_ce_loss_weight",
    "arithmetic_encoder_grad_scale",
    "plus_hidden_dim",
    "plus_hidden_layers",
    "num_metric_rows",
    "final_step",
    "train_count",
    "eval_count",
    "best_train_number_step",
    "best_train_number_accuracy",
    "best_train_code_step",
    "best_train_code_accuracy",
    "best_eval_number_step",
    "best_eval_number_accuracy",
    "best_eval_code_step",
    "best_eval_code_accuracy",
    "best_eval_loss_step",
    "best_eval_loss",
    "final_train_number_accuracy",
    "final_train_fixed_number_accuracy",
    "final_train_code_accuracy",
    "final_eval_number_accuracy",
    "final_eval_fixed_number_accuracy",
    "final_eval_code_accuracy",
    "final_eval_loss",
    "best_joint_selection_step",
    "best_joint_selection_loss",
    "final_joint_selection_loss",
    "best_v3_oracle_one_to_one_step",
    "best_v3_oracle_one_to_one_accuracy",
    "final_v3_oracle_one_to_one_accuracy",
    "final_v3_macro_atom_purity",
    "final_v3_active_codes",
    "final_v3_usage_perplexity",
    "final_v3_mapping_majority_agreement",
    "best_canonical_table_step",
    "best_canonical_table_accuracy",
    "final_canonical_table_accuracy",
    "final_canonical_table_ce",
    "final_canonical_table_min_target_probability",
    "best_val_au_step",
    "best_val_au_accuracy",
    "best_val_objective_step",
    "best_val_objective",
    "final_val_au_accuracy",
    "final_val_fixed_au_accuracy",
    "final_val_az_accuracy",
    "final_val_fixed_az_accuracy",
    "final_val_objective",
    "best_val_addition_number_step",
    "best_val_addition_number_accuracy",
    "best_val_addition_exact_code_step",
    "best_val_addition_exact_code_accuracy",
    "final_val_addition_number_accuracy",
    "final_val_addition_fixed_number_accuracy",
    "final_val_addition_exact_code_accuracy",
    "final_codebook_max_abs_drift",
    "final_plus_max_abs_drift",
    "final_source_assignment_agreement",
    "final_source_mapping_majority_agreement",
    "final_source_val_v3_total_loss",
    "final_source_val_oracle_one_to_one_accuracy",
    "final_encoder_relative_l2_from_init",
    "final_decoder_relative_l2_from_init",
    "final_codebook_relative_l2_from_init",
    "baseline_ood_val_au_accuracy",
    "baseline_ood_test_au_accuracy",
    "baseline_ood_test_az_accuracy",
    "baseline_seen_test_au_accuracy",
    "final_ood_test_au_accuracy",
    "final_ood_test_az_accuracy",
    "final_seen_test_au_accuracy",
    "delta_ood_test_au",
    "delta_ood_test_az",
    "seen_retention_delta_au",
    "summary_best_label_free_val_objective",
    "summary_codebook_max_abs_drift",
    "summary_plus_max_abs_drift",
]


def read_metrics(path: Path) -> list[dict[str, str]]:
    if not path.exists():
        return []
    with path.open(newline="", encoding="utf-8") as f:
        return list(csv.DictReader(f))


def read_config(path: Path) -> dict:
    if not path.exists():
        return {}
    with path.open(encoding="utf-8") as handle:
        payload = yaml.safe_load(handle)
    return payload if isinstance(payload, dict) else {}


def read_json(path: Path) -> dict:
    if not path.exists():
        return {}
    payload = json.loads(path.read_text(encoding="utf-8"))
    return payload if isinstance(payload, dict) else {}


def nested_scalar(payload: dict, *keys: str) -> str:
    value = payload
    for key in keys:
        if not isinstance(value, dict) or key not in value:
            return ""
        value = value[key]
    if value is None or isinstance(value, (dict, list)):
        return ""
    return str(value)


def optional_float(row: dict[str, str], key: str) -> float | None:
    try:
        value = float(row[key])
    except (KeyError, TypeError, ValueError):
        return None
    return value if math.isfinite(value) else None


def best_row(rows: list[dict[str, str]], key: str, *, maximize: bool) -> dict[str, str]:
    candidates = [row for row in rows if optional_float(row, key) is not None]
    if not candidates:
        return {}
    return (max if maximize else min)(
        candidates, key=lambda row: optional_float(row, key)
    )


def formal_ledger_text() -> str:
    paths = [RESEARCH_DIR / "ACTIVE_RUNS.md", RESEARCH_DIR / "ARCHIVE.md"]
    return "\n".join(path.read_text(encoding="utf-8") for path in paths if path.exists())


def classify_run(run_name: str, ledger_text: str) -> str:
    lowered = run_name.lower()
    if any(token in lowered for token in ("smoke", "gradcheck", "_tmp", "-tmp")):
        return "smoke"
    if f"`{run_name}`" in ledger_text:
        return "formal"
    return "exploratory"


def config_checkpoint(config: dict, resolved_key: str, source_key: str) -> str:
    value = config.get(resolved_key) or config.get(source_key) or ""
    return str(value) if value is not None else ""


def row_for_run(run_dir: Path, ledger_text: str) -> dict[str, str]:
    run_name = run_dir.name
    config_path = run_dir / "config.yaml"
    metrics_path = run_dir / "metrics.csv"
    summary_path = run_dir / "adaptation_summary.json"
    config = read_config(config_path)
    summary = read_json(summary_path)
    rows = read_metrics(metrics_path)
    run_type = "adaptation" if config.get("adaptation_mode") else "train"
    final = rows[-1] if rows else {}
    best_train_num = best_row(rows, "train_number_accuracy", maximize=True)
    best_train_code = best_row(rows, "train_code_accuracy", maximize=True)
    best_eval_num = best_row(rows, "eval_number_accuracy", maximize=True)
    best_eval_code = best_row(rows, "eval_code_accuracy", maximize=True)
    best_eval_loss = best_row(rows, "eval_loss", maximize=False)
    best_joint_selection = best_row(rows, "eval_joint_selection_loss", maximize=False)
    best_v3_oracle = best_row(
        rows, "v3_diag_oracle_one_to_one_accuracy", maximize=True
    )
    best_canonical_table = best_row(rows, "canonical_table_accuracy", maximize=True)
    best_val_au = best_row(rows, "val_au_accuracy", maximize=True)
    best_val_objective = best_row(rows, "val_objective", maximize=False)
    best_val_addition_number = best_row(
        rows, "val_addition_number_accuracy", maximize=True
    )
    best_val_addition_code = best_row(
        rows, "val_addition_exact_code_accuracy", maximize=True
    )
    resolved_teacher = config.get("resolved_teacher") or {}
    source_plus_checkpoint = config.get("source_plus_checkpoint") or resolved_teacher.get("path") or ""
    return {
        "run_name": run_name,
        "run_type": run_type,
        "run_class": classify_run(run_name, ledger_text),
        "adaptation_mode": str(config.get("adaptation_mode", "")),
        "best_new_content_accuracy": nested_scalar(summary, "best", "new_test", "accuracy"),
        "final_new_content_accuracy": nested_scalar(summary, "final", "new_test", "accuracy"),
        "best_old_content_accuracy": nested_scalar(summary, "best", "old_test", "accuracy"),
        "final_old_content_accuracy": nested_scalar(summary, "final", "old_test", "accuracy"),
        "best_joint_content_oracle": nested_scalar(summary, "best", "joint_test", "oracle_one_to_one"),
        "final_joint_content_oracle": nested_scalar(summary, "final", "joint_test", "oracle_one_to_one"),
        "content_codebook_size": str(config.get("content_codebook_size", "")),
        "best_new_content_purity": nested_scalar(summary, "best", "new_test", "code_purity"),
        "final_new_content_purity": nested_scalar(summary, "final", "new_test", "code_purity"),
        "best_old_content_purity": nested_scalar(summary, "best", "old_test", "code_purity"),
        "final_old_content_purity": nested_scalar(summary, "final", "old_test", "code_purity"),
        "best_joint_content_purity": nested_scalar(summary, "best", "joint_test", "code_purity"),
        "final_joint_content_purity": nested_scalar(summary, "final", "joint_test", "code_purity"),
        "best_joint_content_recognition": nested_scalar(summary, "best", "joint_test", "majority_recognition"),
        "final_joint_content_recognition": nested_scalar(summary, "final", "joint_test", "majority_recognition"),
        "source_replay_enabled": str(config.get("source_replay_enabled", "")),
        "v3_adaptation_scope": str(config.get("v3_adaptation_scope", "")),
        "source_v3_loss_weight": str(config.get("source_v3_loss_weight", "")),
        "ood_self_recon_loss_weight": str(
            config.get("ood_self_recon_loss_weight", "")
        ),
        "predicted_image_recon_loss_weight": str(
            config.get("predicted_image_recon_loss_weight", "")
        ),
        "train_plus_during_adaptation": str(
            config.get("train_plus_during_adaptation", "")
        ),
        "source_update_codebook": str(config.get("source_update_codebook", "")),
        "ood_update_codebook": str(config.get("ood_update_codebook", "")),
        "is_key_run": "yes" if run_name in KEY_RUN_NOTES else "no",
        "note": KEY_RUN_NOTES.get(run_name, ""),
        "config_path": str(config_path.relative_to(ROOT)) if config_path.exists() else "",
        "metrics_path": str(metrics_path.relative_to(ROOT)) if metrics_path.exists() else "",
        "summary_path": str(summary_path.relative_to(ROOT)) if summary_path.exists() else "",
        "source_v3_checkpoint": config_checkpoint(config, "resolved_v3_checkpoint", "v3_checkpoint"),
        "source_plus_checkpoint": str(source_plus_checkpoint),
        "v3_init_mode": str(config.get("v3_init_mode", "checkpoint")),
        "v3_loss_weight": str(config.get("v3_loss_weight", "")),
        "addition_supervision_mode": str(
            config.get("addition_supervision_mode", "perceptual_vq")
        ),
        "canonical_code_mapping_path": config_checkpoint(
            config,
            "resolved_canonical_code_mapping_path",
            "canonical_code_mapping_path",
        ),
        "target_vq_ce_loss_weight": str(
            config.get("target_vq_ce_loss_weight", "")
        ),
        "arithmetic_encoder_grad_scale": str(
            config.get("arithmetic_encoder_grad_scale", "")
        ),
        "plus_hidden_dim": str(config.get("plus_hidden_dim", "")),
        "plus_hidden_layers": str(config.get("plus_hidden_layers", "")),
        "num_metric_rows": str(len(rows)),
        "final_step": final.get("step", str(config.get("max_steps", "")) if summary else ""),
        "train_count": final.get("train_count", ""),
        "eval_count": final.get("eval_count", ""),
        "best_train_number_step": best_train_num.get("step", ""),
        "best_train_number_accuracy": best_train_num.get("train_number_accuracy", ""),
        "best_train_code_step": best_train_code.get("step", ""),
        "best_train_code_accuracy": best_train_code.get("train_code_accuracy", ""),
        "best_eval_number_step": best_eval_num.get("step", ""),
        "best_eval_number_accuracy": best_eval_num.get("eval_number_accuracy", ""),
        "best_eval_code_step": best_eval_code.get("step", ""),
        "best_eval_code_accuracy": best_eval_code.get("eval_code_accuracy", ""),
        "best_eval_loss_step": best_eval_loss.get("step", ""),
        "best_eval_loss": best_eval_loss.get("eval_loss", ""),
        "final_train_number_accuracy": final.get("train_number_accuracy", ""),
        "final_train_fixed_number_accuracy": final.get(
            "train_fixed_number_accuracy", ""
        ),
        "final_train_code_accuracy": final.get("train_code_accuracy", ""),
        "final_eval_number_accuracy": final.get("eval_number_accuracy", ""),
        "final_eval_fixed_number_accuracy": final.get(
            "eval_fixed_number_accuracy", ""
        ),
        "final_eval_code_accuracy": final.get("eval_code_accuracy", ""),
        "final_eval_loss": final.get("eval_loss", ""),
        "best_joint_selection_step": best_joint_selection.get("step", ""),
        "best_joint_selection_loss": best_joint_selection.get(
            "eval_joint_selection_loss", ""
        ),
        "final_joint_selection_loss": final.get("eval_joint_selection_loss", ""),
        "best_v3_oracle_one_to_one_step": best_v3_oracle.get("step", ""),
        "best_v3_oracle_one_to_one_accuracy": best_v3_oracle.get(
            "v3_diag_oracle_one_to_one_accuracy", ""
        ),
        "final_v3_oracle_one_to_one_accuracy": final.get(
            "v3_diag_oracle_one_to_one_accuracy", ""
        ),
        "final_v3_macro_atom_purity": final.get("v3_diag_macro_atom_purity", ""),
        "final_v3_active_codes": final.get("v3_diag_active_codes", ""),
        "final_v3_usage_perplexity": final.get("v3_diag_usage_perplexity", ""),
        "final_v3_mapping_majority_agreement": final.get(
            "v3_mapping_majority_agreement", ""
        ),
        "best_canonical_table_step": best_canonical_table.get("step", ""),
        "best_canonical_table_accuracy": best_canonical_table.get(
            "canonical_table_accuracy", ""
        ),
        "final_canonical_table_accuracy": final.get(
            "canonical_table_accuracy", ""
        ),
        "final_canonical_table_ce": final.get("canonical_table_ce", ""),
        "final_canonical_table_min_target_probability": final.get(
            "canonical_table_min_target_probability", ""
        ),
        "best_val_au_step": best_val_au.get("step", ""),
        "best_val_au_accuracy": best_val_au.get("val_au_accuracy", ""),
        "best_val_objective_step": best_val_objective.get("step", ""),
        "best_val_objective": best_val_objective.get(
            "val_objective", nested_scalar(summary, "best_label_free_val_objective")
        ),
        "final_val_au_accuracy": final.get(
            "val_au_accuracy", nested_scalar(summary, "final", "ood_val", "au_accuracy")
        ),
        "final_val_fixed_au_accuracy": final.get(
            "val_fixed_au_accuracy",
            nested_scalar(summary, "final", "ood_val", "fixed_au_accuracy"),
        ),
        "final_val_az_accuracy": final.get(
            "val_az_accuracy", nested_scalar(summary, "final", "ood_val", "az_accuracy")
        ),
        "final_val_fixed_az_accuracy": final.get(
            "val_fixed_az_accuracy",
            nested_scalar(summary, "final", "ood_val", "fixed_az_accuracy"),
        ),
        "final_val_objective": final.get("val_objective", ""),
        "best_val_addition_number_step": best_val_addition_number.get("step", ""),
        "best_val_addition_number_accuracy": best_val_addition_number.get(
            "val_addition_number_accuracy", ""
        ),
        "best_val_addition_exact_code_step": best_val_addition_code.get("step", ""),
        "best_val_addition_exact_code_accuracy": best_val_addition_code.get(
            "val_addition_exact_code_accuracy", ""
        ),
        "final_val_addition_number_accuracy": final.get(
            "val_addition_number_accuracy", ""
        ),
        "final_val_addition_fixed_number_accuracy": final.get(
            "val_addition_fixed_number_accuracy", ""
        ),
        "final_val_addition_exact_code_accuracy": final.get(
            "val_addition_exact_code_accuracy", ""
        ),
        "final_codebook_max_abs_drift": final.get(
            "codebook_max_abs_drift", nested_scalar(summary, "codebook_max_abs_drift")
        ),
        "final_plus_max_abs_drift": final.get(
            "plus_max_abs_drift", nested_scalar(summary, "plus_max_abs_drift")
        ),
        "final_source_assignment_agreement": final.get(
            "source_assignment_agreement",
            nested_scalar(summary, "final", "source_assignment_agreement"),
        ),
        "final_source_mapping_majority_agreement": final.get(
            "source_mapping_majority_agreement",
            nested_scalar(
                summary,
                "final",
                "source_mapping_majority_agreement",
                "agreement",
            ),
        ),
        "final_source_val_v3_total_loss": final.get(
            "source_val_v3_total_loss",
            nested_scalar(summary, "final", "source_val_v3_loss", "v3_total_loss"),
        ),
        "final_source_val_oracle_one_to_one_accuracy": final.get(
            "source_val_oracle_one_to_one_accuracy",
            nested_scalar(summary, "final", "source_val", "oracle_one_to_one_accuracy"),
        ),
        "final_encoder_relative_l2_from_init": final.get(
            "encoder_relative_l2_from_init",
            nested_scalar(summary, "encoder_drift", "relative_l2"),
        ),
        "final_decoder_relative_l2_from_init": final.get(
            "decoder_relative_l2_from_init",
            nested_scalar(summary, "decoder_drift", "relative_l2"),
        ),
        "final_codebook_relative_l2_from_init": final.get(
            "codebook_relative_l2_from_init",
            nested_scalar(summary, "codebook_drift", "relative_l2"),
        ),
        "baseline_ood_val_au_accuracy": nested_scalar(
            summary, "baseline", "ood_val", "au_accuracy"
        ),
        "baseline_ood_test_au_accuracy": nested_scalar(
            summary, "baseline", "ood_test", "au_accuracy"
        ),
        "baseline_ood_test_az_accuracy": nested_scalar(
            summary, "baseline", "ood_test", "az_accuracy"
        ),
        "baseline_seen_test_au_accuracy": nested_scalar(
            summary, "baseline", "seen_test", "au_accuracy"
        ),
        "final_ood_test_au_accuracy": nested_scalar(
            summary, "final", "ood_test", "au_accuracy"
        ),
        "final_ood_test_az_accuracy": nested_scalar(
            summary, "final", "ood_test", "az_accuracy"
        ),
        "final_seen_test_au_accuracy": nested_scalar(
            summary, "final", "seen_test", "au_accuracy"
        ),
        "delta_ood_test_au": nested_scalar(summary, "delta_ood_test_au"),
        "delta_ood_test_az": nested_scalar(summary, "delta_ood_test_az"),
        "seen_retention_delta_au": nested_scalar(summary, "seen_retention_delta_au"),
        "summary_best_label_free_val_objective": nested_scalar(
            summary, "best_label_free_val_objective"
        ),
        "summary_codebook_max_abs_drift": nested_scalar(
            summary, "codebook_max_abs_drift"
        ),
        "summary_plus_max_abs_drift": nested_scalar(summary, "plus_max_abs_drift"),
    }


def copy_key_run_files(run_dir: Path) -> None:
    if run_dir.name not in KEY_RUN_NOTES:
        return
    dest = KEY_RUNS_DIR / run_dir.name
    dest.mkdir(parents=True, exist_ok=True)
    for filename in [
        "config.yaml",
        "v3_effective_config.yaml",
        "validation_triplets.json",
        "training_data_manifest.json",
        "metrics.csv",
        "baseline.json",
        "adaptation_summary.json",
        "best_1_evaluation.json",
        "continuation_from_20000.json",
        "config_step_20000.yaml",
        "v3_best_1_mapping_evaluation.json",
        "v3_best_1_mapping.csv",
        "optimization_diagnostic/summary.json",
        "optimization_diagnostic/input_geometry_control.json",
        "optimization_diagnostic/projected_test_representation.json",
    ]:
        src = run_dir / filename
        if src.exists():
            (dest / filename).parent.mkdir(parents=True, exist_ok=True)
            shutil.copy2(src, dest / filename)


def main() -> None:
    RECORDS_DIR.mkdir(parents=True, exist_ok=True)
    KEY_RUNS_DIR.mkdir(parents=True, exist_ok=True)
    run_dirs = sorted(path for path in RUNS_DIR.iterdir() if path.is_dir()) if RUNS_DIR.exists() else []
    ledger_text = formal_ledger_text()
    rows = [row_for_run(run_dir, ledger_text) for run_dir in run_dirs]
    for run_dir in run_dirs:
        copy_key_run_files(run_dir)
    with MANIFEST_PATH.open("w", newline="", encoding="utf-8") as f:
        writer = csv.DictWriter(f, fieldnames=FIELDS, lineterminator="\n")
        writer.writeheader()
        writer.writerows(rows)
    key_count = sum(1 for row in rows if row["is_key_run"] == "yes")
    formal_count = sum(1 for row in rows if row["run_class"] == "formal")
    adaptation_count = sum(1 for row in rows if row["run_type"] == "adaptation")
    print(
        f"Wrote {MANIFEST_PATH.relative_to(ROOT)} with {len(rows)} runs "
        f"({formal_count} formal, {adaptation_count} adaptation, {key_count} key)."
    )
    print(f"Copied key run config/metrics under {KEY_RUNS_DIR.relative_to(ROOT)}.")


if __name__ == "__main__":
    main()
