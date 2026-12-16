"""Run artifacts shared by the command line and the desktop app."""

from __future__ import annotations

import json
from pathlib import Path


def save_metrics(directory: Path, summary: dict) -> None:
    """Save the same payload the CLI emits on the METRICS_JSON line."""
    path = Path(directory) / "metrics.json"
    path.write_text(json.dumps(summary, ensure_ascii=False, indent=2, allow_nan=False) + "\n", encoding="utf-8")
