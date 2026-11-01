"""Pre-collected (exhaustive) results used instead of running the application.

Some applications (e.g. Quicksilver and LULESH on an AMD MI210) were measured
exhaustively ahead of time. Their YAML sets ``kernel.execution.results_csv``,
and LASeR then reads each configuration's outcome from that CSV instead of
compiling and running it. The CSV needs one column per tuning parameter, a
``speedup`` column, and optionally ``runtime_seconds``, a status column
(``status`` or ``compilation_status``) and ``error_message``.
"""

from __future__ import annotations

import csv
import math
from functools import lru_cache
from pathlib import Path
from typing import Any

_LASER_ROOT = Path(__file__).resolve().parent.parent
_SUCCESS_STATUSES = {"success", "ok"}


def normalize_value(value: Any) -> str:
    """Canonical text for matching a parameter value against a CSV cell."""
    if value is None or value == "":
        return ""
    try:
        numeric = float(value)
    except (TypeError, ValueError):
        return str(value)
    if math.isnan(numeric):
        return ""
    return str(int(numeric)) if numeric.is_integer() else str(numeric)


def active_parameters(
    parameters: dict[str, Any], tuning_parameters: dict[str, Any]
) -> dict[str, Any]:
    """Blank out parameters whose ``depends_on`` condition is not met.

    E.g. Quicksilver's ``batch_size`` only applies when ``batch_mode`` is B;
    the CSV leaves it empty in mode A, so it must not take part in matching.
    """
    resolved = dict(parameters)
    for name, specification in tuning_parameters.items():
        dependency = (specification or {}).get("depends_on")
        if not isinstance(dependency, dict):
            continue
        controller = dependency.get("parameter")
        allowed = {
            item.strip() for item in str(dependency.get("condition", "")).split(" or ")
        }
        if controller and normalize_value(resolved.get(controller)) not in allowed:
            resolved[name] = None
    return resolved


class ResultsTable:
    """Exact-match lookup of configuration outcomes in a results CSV."""

    def __init__(self, path: str | Path, tuning_parameters: dict[str, Any]) -> None:
        csv_path = Path(path)
        if not csv_path.is_absolute():
            csv_path = _LASER_ROOT / csv_path
        self.path = csv_path
        self.tuning_parameters = tuning_parameters
        self.parameter_names = list(tuning_parameters)
        with csv_path.open(newline="", encoding="utf-8-sig") as stream:
            rows = list(csv.DictReader(stream))
        missing = [
            name for name in [*self.parameter_names, "speedup"]
            if rows and name not in rows[0]
        ]
        if not rows or missing:
            raise ValueError(
                f"results CSV {csv_path} is empty or lacks columns {missing}"
            )
        self._rows = {self._key(row): row for row in rows}

    def _key(self, values: dict[str, Any]) -> tuple[str, ...]:
        return tuple(normalize_value(values.get(name)) for name in self.parameter_names)

    def lookup(self, parameters: dict[str, Any]) -> dict[str, Any]:
        """Return status, runtime_seconds, speedup and error_message."""
        row = self._rows.get(
            self._key(active_parameters(parameters, self.tuning_parameters))
        )
        if row is None:
            return {
                "status": "execution_failed",
                "runtime_seconds": None,
                "speedup": None,
                "error_message": "configuration not present in results CSV",
            }
        status = (row.get("status") or row.get("compilation_status") or "success").strip()
        if status.lower() not in _SUCCESS_STATUSES:
            return {
                "status": "execution_failed",
                "runtime_seconds": None,
                "speedup": None,
                "error_message": row.get("error_message") or f"recorded status {status}",
            }
        speedup = float(row["speedup"])
        runtime = row.get("runtime_seconds")
        return {
            "status": "success",
            "runtime_seconds": float(runtime) if runtime else None,
            "speedup": speedup,
            "error_message": None,
        }


@lru_cache(maxsize=None)
def _load(path: str, parameters_key: str) -> ResultsTable:
    import json

    return ResultsTable(path, json.loads(parameters_key))


def results_table_for(app_config: dict[str, Any]) -> ResultsTable | None:
    """Return the configured results table, or None for live execution."""
    import json

    kernel = app_config.get("kernel") or {}
    path = (kernel.get("execution") or {}).get("results_csv")
    if not path:
        return None
    return _load(
        str(path), json.dumps(kernel.get("tuning_parameters") or {}, sort_keys=True)
    )
