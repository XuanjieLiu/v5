# Offline Research Reports / 2026-11-02

Two evidence-only report builds; no training, model inference, checkpoint
selection change, or new scientific experiment.

- [Updated color fine-tuning report](../../../reports/2026-10-25-one-image-adaptation-and-arithmetic/index.html):
  adds R12/R13 and a matched fixed/open image-EMA codebook comparison.
- [New-content fine-tuning report](../../../reports/2026-11-02-new-content-finetuning-and-codebook-capacity/index.html):
  ten runs covering K22, K32, new colors and old-content no-replay controls.

## Data Checks

The old builder verifies identical 32,768-image OOD test pages across all13
runs, old-test count160000, selected checkpoint against logged validation
objective, and fixed/open codebook flags. Open-VQ addition diagnostics come
from the existing October31 acceptance audit, copied into the portable report.

The new builder verifies22xK test contingencies with2048 images per label,
calibration with128 per label, all state-specific majority recognition values
against current calibration maps, and code purity from saved test counts.
Matched arms use identical full-test paths. Best is checked against minimum
new-validation reconstruction. All exported artifact sources carry SHA256.

## Browser Checks

All Python, building, PNG export and Playwright checks ran on SLURM compute
nodes. Browser dependencies were installed into a temporary compute-node
directory, not the project environment. Static compilation also passed.

Both reports are copied to a temporary detached folder and opened via
`file://`; HTTP requests are blocked and recorded. Checks cover1440,1024,768
and390px widths, absence of page overflow, local assets/anchors, numeric-table
alignment, checkpoint-specific metric galleries, reconstruction tabs, model
previews, keyboard close, source disclosures and no JavaScript errors.

- [Old report validation](old/validation.json):62 distinct checkpoint links,
  156 gallery image references.
- [New report validation](new/validation.json):68 distinct checkpoint links,
  180 gallery image references.

Desktop/mobile screenshots are stored in the adjacent `old/` and `new/`
directories. Representative framework, tables, data examples and galleries
were visually inspected. Exact validation job IDs are in the JSON outputs.

## Interpretation Boundaries

Appended codes use unlabeled new-training KMeans features, not random vectors.
The existing replay0 failures use OLD colors; new-style/new-only is unrun.
K22/K32 differs in forward/history as well as K. These caveats are explicit
in the report rather than silently turned into unsupported causal claims.
