# H24 Open-codebook Acceptance

Reviewed 2026-10-31. Scientific interpretation is canonical in
[RQ4 H24 acceptance](../../../research/directions/RQ4_AGUSA.md#h24-acceptance-2026-10-31).

## Artifacts

- [audit.json](audit.json): matched-artifact checks, checkpoint health, fresh
  source mappings, read-only operator probes, error pairs and paired bootstrap.
- [comparison.csv](comparison.csv): best/final recognition, reconstruction,
  codebook movement, MLCCR and addition metrics for the four fitted models.
- [Audit script](../../../scripts/audit_open_codebook_finetuning.py): rerunnable
  on an allocated SLURM GPU; not on a login node.

## Protocol

Compare jobs257648/257649 (open image-EMA) to246905/246944 (frozen VQ), all
subset seed1, optimization seed0,128 training fragments, random-style triplets,
batch170, LR1e-4,10k steps. The plus arm uses coefficient.0049/target weight1.
Within each arithmetic arm the only configuration change is `ood_update_codebook`.
Training manifests, validation triplets, effective V3 configs and initial
recognition results match exactly. Each arm has42 evaluation rows, finite
losses and510 images per training batch. Weighted components sum to the logged
optimizer loss. All four select best500 by V3 validation loss; final is10000.

Full-test recognition values come from the saved summaries on identical page
lists (32768 OOD/160000 old fragments). The audit does not reselect checkpoints
or recompute full-test recognition. It reloads all eight checkpoints, verifies
VQ/teacher state, re-estimates source mapping counts against the saved mappings,
and reruns held-out addition plus all136 canonical majority-code relations.
Addition on the no-plus models is a post-hoc probe, not part of their training.
Image addition uses128 fixed validation triples, covering86 distinct pairs.
Both plus arms' recomputed addition metrics agree with their saved results.
All model/BN/VQ and teacher tensors remain exact through each probe; no parameter
receives a gradient. Only image-EMA codebook buffers differ from the source
in open checkpoints, while frozen-codebook and pretrained plus tensors match.

The paired bootstrap uses2000 resamples of paired OOD test pages stratified
by eight styles. Its uncertainty is conditional on these fitted checkpoints,
not on optimization/subset seeds. It must not be used to claim seed robustness.
Final open-minus-frozen no-plus OOD gain is4.504 points (CI4.333 to4.678), with
old loss1.369 points. Final arithmetic-minus-no-plus under open VQ is-.027
OOD points (CI-.085 to.031), but operator LMCA is135/136 versus79/136.

## Execution

Read-only GPU job257843 completed the audit with `OPEN_CODEBOOK_ACCEPTANCE_PASS`.
Earlier attempt257842 was killed before producing audit outputs; it is not
counted as evidence. No training was restarted. Training scheduler accounting
was unavailable (slurmdbd connection refused); completion is established by
terminal logs, expected metrics steps and best/final checkpoint contents.
