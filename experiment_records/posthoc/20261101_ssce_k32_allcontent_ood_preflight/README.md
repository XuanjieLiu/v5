# All-Content OOD K32 Preflight

SLURM job259534 on ws-l1-018, 2026-11-01. Engineering validation only, NOT
scientific evidence. See [RQ5 H5](../../../research/directions/RQ5_NEW_CONTENT.md#h5-all-new-style-old16--new6-2026-11-01).

Commands inside the GPU allocation (`xuanjie` env):

```bash
python -m pytest tests -q
python scripts/generate_hex_allcontent_ood.py --workers 4
python scripts/check_content_k32.py --allcontent-ood
python scripts/check_research_docs.py
```

149 tests and24 subtests passed. Dataset audit verifies both domains' complete
file hashes, split-disjoint names and image hashes, all22 characters, only the
eight OOD styles,256/64/256 pages per style/domain, and balanced full-page
loaders with one style per sample. No existing dataset was modified.

Both10-step full768-image CUDA smokes passed. Old16 atom/EMA prefix and all
source tensors exactly match original RANK2 epoch59; appended16 centroids use
only unlabeled NEW TRAIN features. Shared expansion SHA256:
`a35c2ea9eeddceb8dde49269ab2d180b8f1aa7938c67623b8c6dc76a28b2eb03`.

Encoder/decoder gradients are nonzero, VQ optimizer gradients zero, image-EMA
changes codebook state. Losses are finite and optimizer total equals the two
weighted domain objectives. Baselines match across arms. Checkpoints contain
32-atom V3 state; current joint22x32 mapping, majority/purity metrics and
initial/best/final visualization paths work. Hungarian metrics remain null.
Evaluation state drift is zero by the entrypoint's full state assertion.
Temporary smoke checkpoints were discarded; lightweight evidence is retained.

Artifacts: [checks.json](checks.json), [dataset_audit.json](dataset_audit.json),
`v3loss0/` and `v3loss1/` configs, metrics and representative plots.
Raw preflight output is local `preflight.log` (ignored by git).

Formal jobs259544/259545 were submitted only AFTER this preflight passed:
prefix `20261101-2151`,
`hex_rank2_allcontent_ood_k32_mixed_replay1_v3loss{0,1}_s0_10k`.
Each gets1 RTX5000 Ada,32GB,4CPU,24h,10000 steps. These start fresh, not from
either smoke or trained H3 checkpoint. In this dataset "old" denotes old
CONTENT in NEW colors; original old-color retention is not measured here.
