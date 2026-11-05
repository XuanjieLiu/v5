# Single Mixed-Forward Continuation Preflight

GPU job259046 on2026-11-01 passed43 tests plus24 subtests, followed by10 real
updates of EACH replay arm from its existing10000-step `latest.pt`.
[Raw checks](checks.json), [checker](../../../scripts/check_content_mixed_resume.py),
[registered protocol](../../../research/directions/RQ5_NEW_CONTENT.md#h2-mixed-forward-continuation-2026-11-01).

Validated at the full formal768-image batch (new64x6 plus old24x16):

- Strict model state and exact AdamW moments/step restoration; step ends10010.
- One encoder and one decoder call; all active BN layers increment once per
  update. Native `encoder.bn_c/bn_s` are defined but unused; their counters do
  not change. The first checker incorrectly assumed those modules were called;
  the corrected assertion verifies actual BN calls and their matching counters.
- One frozen-for-loss VQ assignment; unchanged VQ state until the separate
  pooled image-EMA call. VQ parameter gradients remain zero, EMA state moves.
- New6/old16 page axes restored correctly before the native V3 losses.
- Per-domain commitment means reproduce the native pooled commitment when
  image-weighted; summed objectives retain the original domain weighting.
- Encoder/decoder gradients nonzero; all component losses finite.
- Balanced22-class mapping, physical-code confusion/usage and reconstruction
  bundles render; evaluation and visualization cause exactly zero model/BN/VQ
  drift and accumulate no parameter gradients.

Smoke checkpoints/figures lived in temporary directories and were removed on
exit. Parent checkpoints were read only. This establishes engineering readiness,
not scientific convergence or BN-recovery evidence. The new continuation is
an explicit forward-mode change, not a bitwise duration-only resume; legacy
checkpoints have no RNG/sampler cursors, so seed0 shuffle restarts are recorded.
