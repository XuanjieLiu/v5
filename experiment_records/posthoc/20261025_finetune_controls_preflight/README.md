# H22/H23 engineering preflight

CUDA job247539 ran all four configs for10 updates on an allocated RTX5000 Ada.
CPU job247549 passed124 unit tests, documentation checks, and the artifact audit
saved in [checks.json](checks.json). No Python experiment ran on the login node.

Verified: matching R10/R11 training-image subsets;128 versus32768 distinct
fragments;510 image slots/update; finite loss components summing to the total;
nonzero encoder/decoder gradients; exactly frozen VQ/plus; zero BN buffer
drift only in the BN-fixed arm; equal initial source/full-page health losses
and the intended reconstruction multiplier3 for the old-scale arm.

These are engineering checks, not scientific adaptation results. Formal job
IDs and configs are in [Active runs](../../../research/ACTIVE_RUNS.md).
