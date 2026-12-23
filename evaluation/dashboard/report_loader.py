"""Safe loader exposing persisted evaluation reports to the Streamlit dashboard."""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any

DEFAULT_REPORTS_DIR = Path(__file__).resolve().parents[1] / "reports"


def _load_json(path: Path) -> dict[str, Any] | None:
    if not path.is_file():
        return None
    try:
        data = json.loads(path.read_text(encoding="utf-8"))
        return data if isinstance(data, dict) else None
    except (OSError, json.JSONDecodeError):
        return None


def load_latest_reports(reports_dir: Path | None = None) -> dict[str, dict[str, Any] | None]:
    target = reports_dir or DEFAULT_REPORTS_DIR
    return {
        "retrieval": _load_json(target / "retrieval_latest.json"),
        "rag": _load_json(target / "rag_latest.json"),
        "benchmark": _load_json(target / "benchmark_latest.json"),
    }


def list_historical_runs(reports_dir: Path | None = None) -> list[dict[str, Any]]:
    target = reports_dir or DEFAULT_REPORTS_DIR
    if not target.is_dir():
        return []
    runs: list[dict[str, Any]] = []
    for path in sorted(target.glob("*.json"), reverse=True):
        if path.name.endswith("_latest.json"):
            continue
        data = _load_json(path)
        if data is None:
            continue
        runs.append(
            {
                "run_id": data.get("run_id", path.stem),
                "run_type": data.get("run_type", "unknown"),
                "dataset_version": data.get("dataset_version", "unknown"),
                "timestamp_utc": (data.get("environment") or {}).get("timestamp_utc", "—"),
                "embedder_model": data.get("embedder_model", "—"),
            }
        )
    return runs
