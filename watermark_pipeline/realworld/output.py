from __future__ import annotations

import csv
import json
from pathlib import Path
from typing import Any


def write_realworld_json(result: dict[str, Any], path: str | Path) -> Path:
    target = Path(path)
    target.parent.mkdir(parents=True, exist_ok=True)
    target.write_text(json.dumps(result, indent=2), encoding="utf-8")
    return target


def _write_rows(rows: list[dict[str, Any]], path: str | Path, fallback: str) -> Path:
    target = Path(path)
    target.parent.mkdir(parents=True, exist_ok=True)
    fields = list(rows[0]) if rows else [fallback]
    with target.open("w", newline="", encoding="utf-8") as handle:
        writer = csv.DictWriter(handle, fieldnames=fields)
        writer.writeheader()
        writer.writerows(rows)
    return target


def write_realworld_summary_csv(result: dict[str, Any], path: str | Path) -> Path:
    return _write_rows(list(result.get("summaries", [])), path, "method_id")


def write_realworld_scenario_csv(result: dict[str, Any], path: str | Path) -> Path:
    return _write_rows(list(result.get("scenario_summaries", [])), path, "scenario_id")


__all__ = [
    "write_realworld_json",
    "write_realworld_summary_csv",
    "write_realworld_scenario_csv",
]
