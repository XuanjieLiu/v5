# Active formal V5 runs

Smoke and exploratory runs are excluded.

Updated 2026-11-21.

An authorized source-age campaign is queued; individual FT jobs are dispatched
only after source snapshots. H5 jobs259544/259545 completed10000 steps and are
archived below. The IBP audio source-pretraining lifecycle is owned by the
[VVI active ledger](../../variance-versus-invariance/experiment_log/ACTIVE_RUNS.md),
with the cross-project plan in [RQ6](directions/RQ6_INDUCTIVE_BIAS_PERSISTENCE.md).
Audio source job280419 completed but failed its gate; no OOD FT launched.
Matched mel REPO/MEAN source retries298789/298790 completed2000epochs each
and are archived in VVI. Their [acceptance and audio](../../variance-versus-invariance/experiment_log/analyses/20261119_INSNOTES_REPO_ACCEPTANCE.md)
show improved MEAN reconstruction/mapping but remaining instrument-dependent
code permutations; neither passes the source gate. User-authorized [R1 source
continuations309229/309230](../../variance-versus-invariance/experiment_log/analyses/20261119_INSNOTES_REPO_CONTINUATION.md)
completed10000epochs/300k updates and were accepted2026-11-20. Best-val1:1
is fragment.332083/MEAN.791667; both still fail the source gate. See
[10000epoch acceptance](../../variance-versus-invariance/experiment_log/analyses/20261120_INSNOTES_10000E_ACCEPTANCE.md).
The image RD-V3 pair310475/310476 completed200epochs and moved to VVI ARCHIVE.
[Acceptance](../../variance-versus-invariance/experiment_log/analyses/20261121_RD_HEX_ACCEPTANCE_AND_SOURCE_AGE.md)
selects LR1e-4 by source-val loss, with continuous-leakage caveats. Source
replica312731 waits on GPU preflight312730; no third recon-only source control.

## Registered IBI source-age transfer

Protocol: [RQ6](directions/RQ6_INDUCTIVE_BIAS_PERSISTENCE.md#rd-v3-source-age-transfer-2026-11-21).
12 matched10k FT tasks, from completed1/5/20/50epoch source snapshots.
At registration no downstream jobs exist. The live machine-written receipt
`runs/campaigns/20261121_rd_source_age/submitted_jobs.json` is created when
source312731 starts and records individual Slurm IDs/status. Update this table
from the receipt on acceptance; never infer launch from config existence.

| ID | Run | Config | Prerequisite | Registration state |
|---|---|---|---|---|
| RD-E001-newstyle | `20261121-1519__ibi_rd_e001_newstyle_v3loss0_s0_10k` | [config](../configs/ibi/rd_e001_newstyle_10k.yaml) | source snapshot 0 | not yet submitted; automated dispatch |
| RD-E005-newstyle | `20261121-1519__ibi_rd_e005_newstyle_v3loss0_s0_10k` | [config](../configs/ibi/rd_e005_newstyle_10k.yaml) | source snapshot 4 | not yet submitted; automated dispatch |
| RD-E020-newstyle | `20261121-1519__ibi_rd_e020_newstyle_v3loss0_s0_10k` | [config](../configs/ibi/rd_e020_newstyle_10k.yaml) | source snapshot 19 | not yet submitted; automated dispatch |
| RD-E050-newstyle | `20261121-1519__ibi_rd_e050_newstyle_v3loss0_s0_10k` | [config](../configs/ibi/rd_e050_newstyle_10k.yaml) | source snapshot 49 | not yet submitted; automated dispatch |
| RD-E001-newcontent | `20261121-1519__ibi_rd_e001_newcontent_v3loss0_s0_10k` | [config](../configs/ibi/rd_e001_newcontent_10k.yaml) | source snapshot 0 | not yet submitted; automated dispatch |
| RD-E005-newcontent | `20261121-1519__ibi_rd_e005_newcontent_v3loss0_s0_10k` | [config](../configs/ibi/rd_e005_newcontent_10k.yaml) | source snapshot 4 | not yet submitted; automated dispatch |
| RD-E020-newcontent | `20261121-1519__ibi_rd_e020_newcontent_v3loss0_s0_10k` | [config](../configs/ibi/rd_e020_newcontent_10k.yaml) | source snapshot 19 | not yet submitted; automated dispatch |
| RD-E050-newcontent | `20261121-1519__ibi_rd_e050_newcontent_v3loss0_s0_10k` | [config](../configs/ibi/rd_e050_newcontent_10k.yaml) | source snapshot 49 | not yet submitted; automated dispatch |
| RD-E001-content_style | `20261121-1519__ibi_rd_e001_content_style_v3loss0_s0_10k` | [config](../configs/ibi/rd_e001_content_style_10k.yaml) | source snapshot 0 | not yet submitted; automated dispatch |
| RD-E005-content_style | `20261121-1519__ibi_rd_e005_content_style_v3loss0_s0_10k` | [config](../configs/ibi/rd_e005_content_style_10k.yaml) | source snapshot 4 | not yet submitted; automated dispatch |
| RD-E020-content_style | `20261121-1519__ibi_rd_e020_content_style_v3loss0_s0_10k` | [config](../configs/ibi/rd_e020_content_style_10k.yaml) | source snapshot 19 | not yet submitted; automated dispatch |
| RD-E050-content_style | `20261121-1519__ibi_rd_e050_content_style_v3loss0_s0_10k` | [config](../configs/ibi/rd_e050_content_style_10k.yaml) | source snapshot 49 | not yet submitted; automated dispatch |

## Previous Acceptance Notes

H5 jobs259544/259545 completed10k. [H5 acceptance](directions/RQ5_NEW_CONTENT.md#h5-acceptance-2026-11-01):
all-new-style K32 weight0 selects8500, final new/old99.984%/99.783% and joint
purity99.838%; weight1 best=final10000 reaches99.194%/97.928%/98.273%.
Both pass pilot gates with32 active codes/MLCCR22=1, no incremental V3-loss
benefit. Pink contributes596/778 weight1 errors. Code identities still migrate;
old means old CONTENT in new colors, NOT original-color retention.
[GPU audit259588](../experiment_records/posthoc/20261101_ssce_k32_allcontent_ood_acceptance/README.md)
reproduces initial/best/final45056-image results with no eval state changes;
22 tests pass. Seeds and original-color retention evaluation remain proposed.

H4 jobs259365/259366 completed10k, both selecting best9750 by new-validation
reconstruction. [H4 acceptance](directions/RQ5_NEW_CONTENT.md#h4-acceptance-2026-11-01):
replay0 V3-loss0/1 final new recognition67.936%/59.928%, old29.193%/46.487%,
joint purity39.866%/50.153%. New-only purity stays100%, but old labels merge
and collide with new codes. Native EMA reset events rise8.50x/12.87x versus
replay1; removing replay also halves image-EMA count scale. Both fail the
registered gates, not merely a fixed-mapping artifact. Read-only GPU
[audit259429](../experiment_records/posthoc/20261101_ssce_k32_replay0_acceptance/README.md)
reproduces all best/final45056-image results with zero evaluation state drift.
An EMA-count/replacement control is proposed, NOT submitted.

H3 jobs259191/259192 completed10k and moved to [Archive](ARCHIVE.md).
[H3 acceptance](directions/RQ5_NEW_CONTENT.md#h3-acceptance-2026-11-01):
no-V3-loss best=final10000 has100% new/old recognition and joint purity;
with-V3-loss best9500/final old99.615%/99.704%, new100%, joint purity99.720%/99.785%.
Both retain32 active codes and pass overcomplete gates; no incremental V3-loss
benefit. Original identities still migrate and new glyphs use pure aliases.
Full-test GPU audit259356 reproduces45056-image results with independent fresh
calibration and no model/BN/VQ updates. No extension; H4 removes replay.

Both SSCE continuations select best37750 by new-validation reconstruction.
[RQ5 H2 acceptance](directions/RQ5_NEW_CONTENT.md#h2-acceptance-2026-11-01):
final joint oracle66.428%/68.362%, old recognition69.357%/73.358%;22 active
codes but only7/16 and3/16 original slots retain their majority label.
Reconstruction improves strongly, not old symbol separability. Read-only
GPU audit259160 reproduces current mappings and identifies strong same-color
style-swap sensitivity. Proposed mean-style/preservation controls are NOT
launched; see [audit](../experiment_records/posthoc/20261101_ssce_mixed_acceptance/README.md).

Jobs257916/257917/257918/257919 completed10k and moved to [Archive](ARCHIVE.md).
[RQ5 H1 acceptance](directions/RQ5_NEW_CONTENT.md#h1-acceptance-2026-11-01): all
four fail joint22-class gates; final joint oracle .384/.408/.576/.735.
All best/final full-test states use22 codes, not a persistent one-dead-code
failure. No-replay recycles original atoms; replay has a large BN train/eval
reconstruction discrepancy, while content mapping remains degraded even with
diagnostic batch statistics. All four have fresh current-map joint matching,
usage, old/new reconstruction and all-atom decoding figures at baseline/best/final.
See [audit](../experiment_records/posthoc/20261101_ssce_acceptance/README.md).
The subsequent mixed-forward continuations are accepted above.

Jobs257648/257649 completed10k and moved to [Archive](ARCHIVE.md).
[H24 acceptance](directions/RQ4_AGUSA.md#h24-acceptance-2026-10-31): image-EMA
no-plus improves final OOD by4.504 points versus frozen VQ, but costs1.369 old
points and ends with MLCCR15/16. With frozen plus, selected500 OOD/old improve
by.449/1.725 points, but final old loses1.666 points. Both retain16 active codes.
Under open VQ, adding arithmetic gives no final OOD gain; old-color forgetting
persists. Neither arm passes the full preregistered improvement gate.
See the [read-only audit](../experiment_records/posthoc/20261031_open_codebook_acceptance/README.md).

Jobs247550/247551/247552/247553 reached10k and moved to [Archive](ARCHIVE.md).
[H22 acceptance](directions/RQ4_AGUSA.md#h22-acceptance-2026-10-26): coefficient.0005
improves best500 old retention slightly versus.0049, but worsens both final
OOD and old; subset1 source5/a mapping becomes ambiguous and LMCA falls to117/136.
[H23 acceptance](directions/RQ4_AGUSA.md#h23-acceptance-2026-10-26): BN-fixed ends at
OOD/old96.509%/99.989%; old-scale HP ends99.454%/97.908%. Neither alone reproduces
historical collapse; old-color rendering remains degraded. Proposed BN-by-HP
interaction and training-seed controls are not submitted. See the
[read-only acceptance audit](../experiment_records/posthoc/20261026_finetune_controls_acceptance/README.md).

Jobs246943/246944 completed10k and moved to [Archive](ARCHIVE.md). Both pass
the [H21 fixed10k gate](directions/RQ4_AGUSA.md#h21-acceptance-2026-10-25):
OOD gains+1.50/+4.34 points over matched no-arithmetic controls; source
identities and frozen teacher/VQ remain intact. Best500 seen retention is
slightly worse, and old-color forgetting persists. GPU audit247023 verifies
matched artifacts and supplements control addition metrics. Independent
optimization-seed replications are proposed, not submitted.

Job246905 completed10k and is archived in [H20 acceptance](directions/RQ4_AGUSA.md#h20-acceptance-2026-10-25).
Subset seed1 improves selected OOD/pink, but worsens seen retention and final
OOD; late errors concentrate on5/a, with two source code identities exchanged.
Artifact audit246929 verifies the matched evaluation and exactly frozen VQ.
No continuation of H20 is submitted; its matched H21 arithmetic arm is complete.

Job246467 completed10k and is archived in [H19 acceptance](directions/RQ4_AGUSA.md#h19-acceptance-2026-10-24).
The one-image/cell run retains16 codes but misses the99% OOD target; its
loss-selected checkpoint is step500. Read-only artifact audit246532 confirms
the same evaluation pools and exactly frozen VQ across all four data budgets.
H19 and its fresh subset-seed control H20 are both complete.
Job246395 completed10k and is archived in [H18 acceptance](directions/RQ4_AGUSA.md#h18-acceptance-2026-10-24).

Job243895 completed10k and is accepted in [H17](directions/RQ4_AGUSA.md#h17-acceptance-2026-10-24).
The16-page/style subset preserves near-perfect OOD recognition; it does not
outperform the256-page/style control overall. Read-only SLURM245920 verifies
identical test page lists, validation triplets and exactly frozen VQ states.
Job241768 completed10k and is accepted in [H16](directions/RQ4_AGUSA.md#h16-acceptance-2026-10-22).
BN/optimization-scale controls are accepted under H23 above.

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
