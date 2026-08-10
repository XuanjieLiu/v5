# RQ1 - V3 representation substrate

## Question

What content width, codebook structure, and native atom dimension provide a
semantic representation on which label-free addition can reasonably operate?

Detailed V3 training evidence is canonical in the VVI
[RQ1 direction](../../../variance-versus-invariance/experiment_log/directions/RQ1_LOW_DIMENSION.md)
and [RQ3 direction](../../../variance-versus-invariance/experiment_log/directions/RQ3_CODEBOOK_SCALING.md).
This file records only their consequences for V5.

## Current Conclusion

- C128/K26 is the smallest tested seed-0 model that enters the semantic phase.
- C64/K26 reconstructs and uses codes but does not organize them semantically.
- Increasing C64 from K26 to K52 does not rescue the phase and later collapses.
- Warm K104 models with native D4/D8 preserve near-perfect semantic purity, but
  their observed-alias addition probes fail. Compact atoms are possible, but
  compactness is not sufficient for arithmetic.

## Evidence

| Setting | Decisive evidence | V5 interpretation |
|---|---|---|
| Old C512/K26 source | oracle exact-code `.8086`, oracle number `.9630` | Perceptual/code ambiguity creates a measurable addition ceiling. |
| C128/K26 epoch 165 | macro `.8610`, weighted/one-to-one `.8479`, active 26, perplexity `25.49` | Accepted AGUSA source. |
| C64/K26 | best macro `.4281`, weighted `.3178`; no stable phase | Clean lower bound below the semantic transition. |
| C64/K52 | best macro `.5138`, then active 16/perplexity `4.36` | More atoms do not compensate for insufficient pathway width. |
| K104-D4/D8 | macro about `.999`, active 104, perplexity about 98 | Native low-D semantics are viable, but aliases need a better arithmetic target. |

## Open Tests

1. Recompute oracle exact-code and number accuracy for C128/K26 epoch 165 using
   the exact AGUSA source mapping and A-U/A-Z evaluation contract.
2. Run C96/K26 under the same 200-epoch VVI protocol to narrow `(64,128]`.
3. Replicate the width boundary across seeds after the midpoint result.
4. Keep V3 semantic acceptance separate from addition acceptance: purity and
   alias geometry do not by themselves prove arithmetic usability.
