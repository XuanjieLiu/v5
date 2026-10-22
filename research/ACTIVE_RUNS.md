# Active formal V5 runs

Smoke and exploratory runs are excluded.

Updated 2026-10-22.

| Run | Job | Config | Purpose / budget |
|---|---|---|---|

No active formal runs. Job241768 completed10k and is accepted in
[H16](directions/RQ4_AGUSA.md#h16-acceptance-2026-10-22) and Archive.
BN/LR causal controls are proposed only; no new training job was submitted.

## Previous Acceptance Notes

[H15 acceptance](directions/RQ4_AGUSA.md#h15-acceptance-2026-10-21): jobs241186/241187
completed10k and moved to Archive. Structure1 collapses to3 active codes and
OOD `.1875`; structure0 reaches final OOD1.0/seen `.993769`, but still forgets
source colors. This is a specific triplet/weight result, not a universal V3 claim.

[H14 acceptance](directions/RQ4_AGUSA.md#h14-acceptance-2026-10-21): V3-only mean/fragment
selected OOD recognition reaches `.998840/.999756`, but source color rendering
degrades. The read-only GPU audit distinguishes partial style overlap, decoder
readout changes and BN drift; see the [diagnostic report](../experiment_records/posthoc/20261021_v3only_color_retention/README.md).

Job236469 is accepted20k in the [recipe comparison](directions/RQ4_AGUSA.md#why-fine-tuning-beats-the-earlier-recipe-2026-10-22).
No-replay best/final OOD is `.875244/.196442`; exact unchanged BN buffers verify
that removing replay did not enable OOD normalization. This is not a matched
arithmetic-removal control, and does not show replay has no negative effect.

Jobs `232377/232378` completed 20k and moved to [Archive](ARCHIVE.md). See
[H12 acceptance](directions/RQ4_AGUSA.md#h12-acceptance-2026-10-18): recon3 improves
average rendering but loses recognition; faster decoding worsens late retention.

Jobs `224225/224226` completed 10000 steps and were
accepted into [Archive](ARCHIVE.md) on 2026-10-17. Both regress after their
label-free selected checkpoint; no unchanged 20k continuation was submitted.

See [RQ4 acceptance](directions/RQ4_AGUSA.md#h11-acceptance-2026-10-17) for the
reconstruction-versus-recognition tradeoff and next diagnostic decisions.
Jobs `223337/223338` completed20k and moved to Archive: both selected teachers
reach number/exact-code/LMCA 1.0; RANK4 latest regresses to .654412.
Jobs `215217/215218` completed20k and moved to Archive; batch64 projCodeRecon
selected/final accuracy is `.669118/.404412` for REPO/MEAN, respectively.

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
