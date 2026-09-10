# Active formal V5 runs

Smoke and exploratory runs are excluded.

Updated 2026-08-29.

| Run ID | Job | Run name | Direction | Purpose |
|---|---:|---|---|---|
| `V5-RQ4-TARGETVQCE-NORECON-S0` | `166847` | `20260829-1143__agusa_pred_targetvqce_v3w30_ce001_frozencb_norecon_s0_10k` | RQ4 | Isolate target-VQ CE as the only OOD adaptation loss by removing triplet reconstruction and all other OOD auxiliaries. |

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
