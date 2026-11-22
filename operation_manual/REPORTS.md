# Offline Research Reports

## Storage Policy

`reports/` is local generated output, not version-controlled source. Ignore
the entire directory, including HTML, images, copied evidence, and ZIP files.
Ignoring files does not remove their local copies or back them up.

Keep the following in Git:

- Report builders and checks under `scripts/`.
- Editable report templates under `scripts/report_templates/`.
- Research conclusions under `research/` and `EXPERIMENT_SUMMARY.md`.
- Lightweight experiment records and configs under `experiment_records/`.
- This operational guide.

Full report snapshots are backed up by downloading the ZIP after each revision.
Do not delete the server copy until the downloaded archive has been verified.
For important reports, retain a dated previous ZIP separately instead of
overwriting the only backup. Git alone may not reproduce every figure when
the required run artifacts or checkpoints are no longer available.

## Report Format

Use `reports/YYYY-MM-DD-descriptive-name/`, containing `index.html` and all
required assets. Reports are English, self-contained snapshots of experiments.
Keep image, stylesheet, script, and evidence links relative to the report
directory. Opening a downloaded report must not require a server or network.

Current report builders:

| Report | Builder | Browser check |
|---|---|---|
| `2026-10-25-one-image-adaptation-and-arithmetic` | `scripts/build_oct25_report.py` | `scripts/check_offline_report.py` |
| `2026-11-02-new-content-finetuning-and-codebook-capacity` | `scripts/build_newcontent_report.py` | `scripts/check_newcontent_report.py` |
| `2026-11-22-rd-v3-source-age-and-ood-transfer` | `scripts/build_rd_v3_report.py` | `scripts/check_rd_v3_report.mjs` |

Run Python builders and browser checks on allocated SLURM compute nodes,
never on the login node. See [README.md](README.md#resource-rule).

## Every Report Update

1. Update the relevant builder or template, then rebuild the report.
2. Check links, images, metric popups, and desktop/mobile layout.
3. Refresh the complete sibling ZIP and verify archive integrity.
4. Deliver the updated ZIP link and download it for local backup.

From `v5/reports/`, set `REPORT_NAME` to the updated directory:

```bash
REPORT_NAME=2026-11-02-new-content-finetuning-and-codebook-capacity
zip -q -r -FS "$REPORT_NAME.zip" "$REPORT_NAME"
unzip -tq "$REPORT_NAME.zip"
sha256sum "$REPORT_NAME.zip"
```

The ZIP must contain the report directory itself and all of its assets. `-FS`
synchronizes removed files as well as additions. Compare the SHA256 after
download; then extract the archive and open its `index.html`.

Do not publish reports or create a separate Site/source repository as part of
routine delivery. Hosting requires a separate explicit request.
