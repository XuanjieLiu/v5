# RQ2 - Addition operator and target geometry

## Question

Which label-free operator target produces useful addition dynamics from a fixed
V3 representation: continuous nearest-VQ regression, categorical atom
prediction, or an alias-invariant objective?

## Current Conclusion

- Direct content prediction with nearest-VQ MSE+L1 can learn and overfit, but its
  C512 full-table accuracy remains moderate and held-out-pair transfer is weak.
- Hard target-VQ CE is the strongest tested categorical objective and now
  qualifies a C128 Teacher A for AGUSA.
- Native D4/D8 probes fail despite excellent V3 semantics. Their per-image
  observed-alias target is multimodal, so this is not evidence that D4 is too small.
- Under a matched C128 source, network, data, seed, and 20k budget, hard-VQ-CE
  is substantially easier to learn than 128D nearest-VQ MSE+L1+commit. This is
  a source-teacher learnability result, not an adaptation-utility comparison.

## Evidence

| Branch | Formal evidence | State |
|---|---|---|
| Direct C512 nearest-VQ MSE+L1 | best full-table number `.4026`; small-split train `.6957` with weak held-out pairs | partial |
| C512 hard target-VQ CE | number around `.658`, exact-code `.593` | supported teacher family |
| K104 native D4/D8 regression | test-style number about `.048/.091` | observed-alias objective not supported |
| C128 Teacher A, code logits + hard CE | selected checkpoint number `.7662`, exact-code `.6190` | teacher gate passed |
| C128 Teacher B, 128D nearest-VQ MSE+L1+commit | selected number `.3117`, exact-code `.2814`; diagnostic peaks `.3723/.3506` | teacher gate failed |

## Matched Teacher Test

Teacher A is fixed evidence: C128/K26, `2048x3`, LR `1e-4`, all 231 A-U
relations, no symmetry, hard target-VQ CE, 20k steps.

Teacher B changed only the operator target:

- `prediction_mode: content`, identity operation space, 128D output.
- Quantize with nearest neighbor against the same frozen K26 source codebook.
- Optimize MSE+L1 on the hard STE output plus explicit prediction commitment.
- Use the same V3 checkpoint, `2048x3` capacity, LR, batch/data split, seed,
  evaluation interval, and 20k budget as Teacher A.
- Apply the same gate: number accuracy at least `.60`, exact-code at least `.50`.

Teacher B completed 20k steps. Its selected minimum-loss checkpoint is step
18000 with number accuracy `.3117` and exact-code accuracy `.2814`; even its
separate diagnostic peaks remain below the `.60/.50` gate. Teacher B is therefore
excluded from adaptation. The matched evidence supports categorical teacher
learnability, while adaptation utility remains untested for latent dynamics.

## Longer-Term Test

If Teacher B fails while source semantics remain healthy, design a target that
is invariant to same-content aliases instead of increasing plus-net capacity.
