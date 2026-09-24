# Active formal V5 runs

Smoke and exploratory runs are excluded.

Updated 2026-09-24.

| Run ID | Job | Run name | Direction | Purpose |
|---|---:|---|---|---|
| `V5-HEX-REPO-PLUS-S0` | `206877` | `20260924-1231__hex_k16_repo_hardce_h2048x3_s0_20k` | HEX addition | Freeze REPO C512/K16 epoch-199 V3 and train a 2048x3 hard target-VQ-CE operator on all 136 ordered no-carry pairs. |
| `V5-HEX-MEAN-PLUS-S0` | `206878` | `20260924-1231__hex_k16_repo_mean_hardce_h2048x3_s0_20k` | HEX addition | Matched operator run using page-mean C512/K16 epoch-49 V3; all settings except the V3 config/checkpoint are identical. |

The oracle prerequisite `161053` passed its gate at step 6000 and is archived.
The AOST continuation/dose batch and both mapping-corrected SRJ replications are
complete and recorded in `ARCHIVE.md`.

Jobs `165421/165422/165423/165424` completed at step 10000 and moved to
`ARCHIVE.md`. The earlier `165396/165397/165405/165406` run directories were
deleted because their figures omitted V3 structure-sum/component/commitment
losses; they contain no retained scientific result.

Jobs `165521/165522` completed at step 10000 and moved to `ARCHIVE.md`. Their
matched comparison does not support an arithmetic-specific adaptation benefit.

Jobs `165990/165991` completed at step 10000 and moved to `ARCHIVE.md`. Removing
L1 is null; target-VQ CE improves late OOD stability at seed 0.
