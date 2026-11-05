# H24 Open-Codebook Preflight

SLURM GPU allocation257639, RTX5000 Ada,2026-10-31. No Python was run on login.
This is an engineering check, not a scientific comparison or weight calibration.

- Static compile plus127 unit tests pass.
- [checks.json](checks.json) contains both10-step smoke results and state checks.
- [Checker](../../../scripts/check_open_codebook_finetuning.py) uses the full
  fine-tuning entry point at batch170/510 images, with reduced evaluation caps.
- Exact subset1 image manifests match H20/H21; both configs differ from their
  frozen-codebook counterparts only by name and `ood_update_codebook:true`.
- VQ hooks observe exactly10 image-training EMA updates per smoke, no state
  changes from prediction, mapping, evaluation or visualization. The plus
  remains exactly pretrained. Native codebook optimizer gradients remain zero;
  only `_codebook` EMA tensors change, not VQ projections.
- Both encoder/decoder gradients are nonzero; arithmetic encoder gradients
  are nonzero in its arm. Every optimizer component is finite and weighted
  sums match totals. Latest checkpoints contain V3 (and frozen plus when used).
- Native real-quantizer unit test verifies prediction uses current atoms,
  prediction/target gradient isolation and no teacher/eval EMA update.
- Source EMA decay.98 and dead-code threshold16 remain unchanged; reopening
  EMA can replace low-usage atoms. The prediction branch remains EMA-frozen.

Submitted formal jobs257648/257649 for10k from the original epoch59, not smoke
or adapted checkpoints. Full protocol: [H24](../../../research/directions/RQ4_AGUSA.md#h24-image-codebook-fine-tuning-2026-10-31).
