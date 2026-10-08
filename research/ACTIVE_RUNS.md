# Active formal V5 runs

Smoke and exploratory runs are excluded.

Updated 2026-10-02.

| Run ID | Job | Run name | Direction | Purpose |
|---|---:|---|---|---|
| HEX-PROJ64-REPO | 215217 | `20261002-1635__hex_k16_repo_projCodeRecon_d8_h512x2_bs64_drop_last_s0_20k` | RQ2 | Fresh 20k: fixed 64-example batches, discard shuffled tails, frozen REPO V3/S, d8/512x2 |
| HEX-PROJ64-MEAN | 215218 | `20261002-1635__hex_k16_repo_mean_projCodeRecon_d8_h512x2_bs64_drop_last_s0_20k` | RQ2 | Matched REPO-MEAN batch64/drop-last repeat; unchanged codeRecon objective |

Both jobs were submitted with `afterok:215215` (GPU smoke), each on `ws-ia`,
1 RTX 5000 Ada GPU, 4 CPUs, 32GB RAM, 24h limit. Logs: each run's `train.log`
and sibling `<run_name>.slurm.log`. Configuration names end in
`projCodeRecon_d8_h512x2_20k_bs64_drop_last.yaml`. See
[RQ2 protocol](directions/RQ2_ADDITION_OPERATOR.md#fixed-64-batch-follow-up-2026-10-02).

Jobs `214998/214999` completed 20k and are archived; the checkpoint
audit/cached-image overfit probes are engineering diagnostics, not additional
formal experiments.

Job `214743` completed the MEAN codeRecon 30k continuation; best/final
accuracy `.845588/.794118`, archived. Both original arms passed 10-step GPU smoke
plus optimizer/checkpoint resume, exact V3/S freeze assertions, and 85 tests.

Initial submissions `212128/212129` failed before Python startup because direct
sbatch execution changed the wrapper's script path. Replacement jobs
`212132/212133` completed 20k and are archived. The continuation uses the
repository wrapper through `--wrap` with an explicit project working directory.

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
