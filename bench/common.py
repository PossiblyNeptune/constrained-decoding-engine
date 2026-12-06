"""Shared helpers for benchmark scripts."""
import csv
import datetime
import os
import platform
import sys
from pathlib import Path

RESULTS = Path(__file__).resolve().parent.parent / "results"


def environment() -> dict:
    import cdengine
    return {
        "date": datetime.date.today().isoformat(),
        "platform": platform.platform(),
        "python": platform.python_version(),
        "cpu_count": os.cpu_count(),
        "cdengine": cdengine.__version__,
    }


def write_csv(name: str, rows: list) -> Path:
    RESULTS.mkdir(exist_ok=True)
    path = RESULTS / name
    with open(path, "w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=list(rows[0].keys()))
        w.writeheader()
        w.writerows(rows)
    print(f"wrote {path}", file=sys.stderr)
    return path
