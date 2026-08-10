#!/usr/bin/env python3
"""Validate the V5 research ledger's local links and stale-status contract."""

from __future__ import annotations

import re
from pathlib import Path
from urllib.parse import unquote


ROOT = Path(__file__).resolve().parents[1]
LINK_PATTERN = re.compile(r"!?(?:\[[^\]]*\])\(([^)]+)\)")
STALE_PATTERNS = {
    "pending 100k run": "obsolete SSJ launch status",
    "teacher training pending": "Teacher A is complete",
    "best_2.pt": "checkpoint policy retains only best_1.pt",
    "best_3.pt": "checkpoint policy retains only best_1.pt",
}
ARCHIVED_DOCS = {ROOT / "EXPERIMENT_REPORT.md", ROOT / "V5_INTEGRATION_SKETCH.md"}


def markdown_files() -> list[Path]:
    files = []
    for path in ROOT.rglob("*.md"):
        if "runs" in path.parts or "experiment_records" in path.parts:
            continue
        files.append(path)
    return sorted(files)


def local_link_target(source: Path, raw_target: str) -> Path | None:
    target = raw_target.strip().strip("<>")
    if not target or target.startswith("#") or "://" in target or target.startswith("mailto:"):
        return None
    target = unquote(target.split("#", 1)[0])
    path = Path(target)
    return path if path.is_absolute() else (source.parent / path).resolve()


def main() -> None:
    errors = []
    files = markdown_files()
    for source in files:
        text = source.read_text(encoding="utf-8")
        for raw_target in LINK_PATTERN.findall(text):
            target = local_link_target(source, raw_target)
            if target is not None and not target.exists():
                errors.append(
                    f"{source.relative_to(ROOT)}: missing link target {raw_target!r}"
                )
        if source not in ARCHIVED_DOCS:
            lowered = text.lower()
            for phrase, reason in STALE_PATTERNS.items():
                if phrase.lower() in lowered:
                    errors.append(
                        f"{source.relative_to(ROOT)}: stale phrase {phrase!r} ({reason})"
                    )

    dashboard = ROOT / "EXPERIMENT_SUMMARY.md"
    dashboard_lines = len(dashboard.read_text(encoding="utf-8").splitlines())
    if dashboard_lines > 150:
        errors.append(f"EXPERIMENT_SUMMARY.md has {dashboard_lines} lines; limit is 150")

    if errors:
        raise SystemExit("Research documentation check failed:\n- " + "\n- ".join(errors))
    print(f"Validated {len(files)} Markdown files; dashboard has {dashboard_lines} lines.")


if __name__ == "__main__":
    main()
