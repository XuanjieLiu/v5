# K32 No-Replay Preflight

SLURM GPU job259356 passed147 tests/24 subtests and BOTH10-step formal384-image
smokes on2026-11-01. [checks.json](checks.json) records the checks; `v3loss0/`
and `v3loss1/` retain lightweight metrics/configs and representative figures.
No smoke checkpoints are retained and no smoke score is scientific evidence.

Reproducer: [check_content_k32.py](../../../scripts/check_content_k32.py)
with `--replay 0` inside a SLURM GPU allocation. It reuses the exact H3 shared
K32 expansion and confirms identical initial scores under the same small eval
pool. Only384 NEW images are optimized, encoder/decoder gradients are nonzero,
VQ optimizer gradients zero, all old training losses zero. Image EMA still
updates all32 slots. Full-entrypoint evaluation keeps old/new diagnostics,
balanced current mapping, null Hungarian fields and32-code figures. Eval model,
BN and VQ state are unchanged. Both latest/best checkpoint shapes are correct.

The accepted [H3 full-test audit](../20261101_ssce_k32_acceptance/README.md)
ran earlier in the same allocation. No Python experiments ran on login.
