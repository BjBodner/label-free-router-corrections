"""Per-iteration progress: one line to stdout (prefixed [iter]) and to <report_dir>/<run>.md.

The report dir comes from $HUBOPT_REPORT_DIR (e.g. the paper folder), else results/progress/.
"""
from __future__ import annotations

import datetime as dt
import os
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]


def report_path(run: str) -> Path:
    d = Path(os.environ.get("HUBOPT_REPORT_DIR", ROOT / "results" / "progress"))
    d.mkdir(parents=True, exist_ok=True)
    return d / f"{run}.md"


def report(run: str, line: str) -> None:
    stamp = dt.datetime.now().strftime("%H:%M:%S")
    print(f"[iter] {line}", flush=True)
    with report_path(run).open("a", encoding="utf-8") as f:
        f.write(f"- {stamp} {line}\n")
