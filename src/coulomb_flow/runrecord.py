"""Run directories: config, provenance, stored results, tables.

Layout written by :func:`start_run`::

    <run>/
      run.json          config + provenance (versions, source hash, time)
      results/*.npz     stored trajectory / prediction objects
      tables/*.csv      evaluation tables (rebuildable from results/)
"""

from __future__ import annotations

import csv
import datetime as _dt
import hashlib
import json
import platform
from pathlib import Path
from typing import Any, Dict, Sequence

import numpy as np

from .trajectory import json_ready

PACKAGE_ROOT = Path(__file__).resolve().parent


def source_hash() -> str:
    """SHA-256 over every ``.py`` file of the installed ``coulomb_flow`` package."""
    digest = hashlib.sha256()
    for path in sorted(PACKAGE_ROOT.rglob("*.py")):
        digest.update(str(path.relative_to(PACKAGE_ROOT)).encode())
        digest.update(path.read_bytes())
    return digest.hexdigest()


def provenance() -> Dict[str, Any]:
    from . import __version__

    return {
        "coulomb_flow_version": __version__,
        "coulomb_flow_source_sha256": source_hash(),
        "python": platform.python_version(),
        "numpy": np.__version__,
        "platform": platform.platform(),
        "created_utc": _dt.datetime.now(_dt.timezone.utc).isoformat(timespec="seconds"),
    }


def start_run(directory: Path, config: Dict[str, Any]) -> Path:
    directory = Path(directory)
    (directory / "results").mkdir(parents=True, exist_ok=True)
    (directory / "tables").mkdir(parents=True, exist_ok=True)
    write_json(directory / "run.json", {"config": config, "provenance": provenance()})
    return directory


def read_run(directory: Path) -> Dict[str, Any]:
    return json.loads((Path(directory) / "run.json").read_text(encoding="utf-8"))


def write_json(path: Path, payload: Dict[str, Any]) -> None:
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(json_ready(payload), indent=2, sort_keys=True) + "\n", encoding="utf-8")


def write_rows(path: Path, rows: Sequence[Dict[str, Any]]) -> None:
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    if not rows:
        path.write_text("", encoding="utf-8")
        return
    fields = list(dict.fromkeys(key for row in rows for key in row))
    with path.open("w", newline="", encoding="utf-8") as handle:
        writer = csv.DictWriter(handle, fieldnames=fields)
        writer.writeheader()
        writer.writerows(rows)
