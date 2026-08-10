# RQ3 - Joint training and codebook coupling

## Question

Can source-domain addition and the original V3 objective improve each other
when trained synchronously on same-style pages?

## Current Conclusion

The tested source-domain joint strategy is not supported. Freezing the codebook
avoids collapse and allows moderate addition learning, but does not produce a
sustained gain in either addition or V3 one-to-one structure. Allowing predicted
codes to update the EMA dictionary is decisively harmful.

## Evidence

| Setting | Decisive evidence | Conclusion |
|---|---|---|
| Early random-style triplet joint run | Violated V3's same-style page assumption | Invalid scientific evidence; retired. |
| SSJ, frozen codebook | peak eval number `.6017`; final step 200000 `.4719`; final one-to-one `.8843` | No sustained mutual improvement. |
| SSJ, open image/prediction codebook | drift `4498.25`; one-to-one `.3195`; eval accuracy `0` | Prediction-driven codebook updates collapse the representation. |

## Directional Target Gradient

The addition objective now supports separated directions:

```text
L_pred   = d(pred_vq, stopgrad(c_vq))
L_target = w(t) d(stopgrad(pred_vq), c_vq)
```

Unit tests prove that `L_pred` cannot update `c`, while `L_target` cannot update
the prediction/plus branch. A CUDA smoke confirms nonzero encoder gradients and
zero plus/codebook drift. This is engineering evidence only; no controlled
source-joint run establishes a scientific gain from `L_target`.

## Decision

Do not expand broad SSJ hyperparameter sweeps. Use the directional mechanism in
RQ4, where the frozen operator and unseen-style shift make causal interpretation
cleaner. Keep the source codebook frozen in the main method.
