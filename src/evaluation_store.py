"""Transactional SQLite membership and result store for LASeR evaluations."""

from __future__ import annotations

import csv
import json
import logging
import sqlite3
import time
import uuid
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Mapping, Sequence

from config_identity import (
    canonicalize_config,
    get_config_hash,
    get_context_hash,
    serialize_canonical,
)
from logging_utils import LOGGER_NAME


logger = logging.getLogger(LOGGER_NAME)
_QUERY_CHUNK_SIZE = 900
_VALID_STATUSES = {"reserved", "evaluated", "failed"}


@dataclass(frozen=True)
class Reservation:
    """Outcome of an atomic configuration reservation attempt."""

    acquired: bool
    config_hash: str
    status: str
    owner: str | None
    previous_result: dict[str, Any] | None = None
    error_message: str | None = None
    recovered_stale_reservation: bool = False


class EvaluationStore:
    """SQLite access boundary; each operation uses its own safe connection."""

    def __init__(self, db_path: str | Path, *, busy_timeout_ms: int = 5000) -> None:
        self.db_path = Path(db_path)
        self.busy_timeout_ms = max(int(busy_timeout_ms), 1)
        self.db_path.parent.mkdir(parents=True, exist_ok=True)
        self._initialize()

    def lookup(self, config_hash: str) -> dict[str, Any] | None:
        records = self.lookup_many([config_hash])
        return records.get(config_hash)

    def lookup_many(self, config_hashes: Sequence[str]) -> dict[str, dict[str, Any]]:
        """Return indexed records for hashes, issuing bounded batch queries."""
        unique_hashes = list(dict.fromkeys(config_hashes))
        found: dict[str, dict[str, Any]] = {}
        if not unique_hashes:
            return found
        with self._connect() as connection:
            for start in range(0, len(unique_hashes), _QUERY_CHUNK_SIZE):
                chunk = unique_hashes[start : start + _QUERY_CHUNK_SIZE]
                placeholders = ",".join("?" for _ in chunk)
                rows = connection.execute(
                    "SELECT config_hash, canonical_config, tuning_context, status, "
                    "evaluation_result, error_message, retry_count, created_at, "
                    "updated_at, reservation_expires_at FROM evaluations "
                    f"WHERE config_hash IN ({placeholders})",
                    chunk,
                ).fetchall()
                for row in rows:
                    record = dict(row)
                    record["canonical_config"] = json.loads(
                        record["canonical_config"]
                    )
                    record["tuning_context"] = json.loads(record["tuning_context"])
                    record["evaluation_result"] = _load_json(
                        record["evaluation_result"]
                    )
                    found[record["config_hash"]] = record
        return found

    def count_for_context(
        self,
        tuning_context: Mapping[str, Any] | None,
        *,
        statuses: Sequence[str] = ("evaluated", "failed", "reserved"),
    ) -> int:
        for status in statuses:
            if status not in _VALID_STATUSES:
                raise ValueError(f"unsupported evaluation status {status!r}")
        placeholders = ",".join("?" for _ in statuses)
        with self._connect() as connection:
            row = connection.execute(
                "SELECT COUNT(*) AS count FROM evaluations "
                "WHERE tuning_context_hash = ? "
                f"AND status IN ({placeholders})",
                (get_context_hash(tuning_context), *statuses),
            ).fetchone()
        return int(row["count"])

    def reserve(
        self,
        config: Mapping[str, Any],
        tuning_context: Mapping[str, Any] | None,
        *,
        schema: Mapping[str, Any] | None = None,
        owner: str | None = None,
        stale_after_seconds: float = 3600,
    ) -> Reservation:
        """Atomically reserve an unseen hash or recover an expired reservation."""
        canonical = canonicalize_config(config, schema=schema)
        config_hash = get_config_hash(
            canonical, tuning_context=tuning_context, schema=None
        )
        canonical_json = serialize_canonical(canonical)
        context_json = serialize_canonical(tuning_context or {})
        context_hash = get_context_hash(tuning_context)
        reservation_owner = owner or str(uuid.uuid4())
        now = time.time()
        expires_at = now + max(float(stale_after_seconds), 1.0)

        with self._connect() as connection:
            connection.execute("BEGIN IMMEDIATE")
            cursor = connection.execute(
                "INSERT OR IGNORE INTO evaluations ("
                "config_hash, canonical_config, tuning_context, "
                "tuning_context_hash, status, reservation_owner, "
                "reservation_expires_at, created_at, updated_at"
                ") VALUES (?, ?, ?, ?, 'reserved', ?, ?, ?, ?)",
                (
                    config_hash,
                    canonical_json,
                    context_json,
                    context_hash,
                    reservation_owner,
                    expires_at,
                    now,
                    now,
                ),
            )
            if cursor.rowcount == 1:
                connection.commit()
                logger.info(
                    "event=dedup_configuration_reserved config_hash=%s",
                    config_hash[:12],
                )
                return Reservation(
                    acquired=True,
                    config_hash=config_hash,
                    status="reserved",
                    owner=reservation_owner,
                )

            recovered = connection.execute(
                "UPDATE evaluations SET reservation_owner = ?, "
                "reservation_expires_at = ?, retry_count = retry_count + 1, "
                "updated_at = ? WHERE config_hash = ? AND status = 'reserved' "
                "AND reservation_expires_at IS NOT NULL "
                "AND reservation_expires_at <= ?",
                (reservation_owner, expires_at, now, config_hash, now),
            )
            if recovered.rowcount == 1:
                connection.commit()
                logger.warning(
                    "event=dedup_stale_reservation_recovered config_hash=%s",
                    config_hash[:12],
                )
                return Reservation(
                    acquired=True,
                    config_hash=config_hash,
                    status="reserved",
                    owner=reservation_owner,
                    recovered_stale_reservation=True,
                )

            row = connection.execute(
                "SELECT status, evaluation_result, error_message, "
                "reservation_owner FROM evaluations WHERE config_hash = ?",
                (config_hash,),
            ).fetchone()
            connection.commit()

        if row is None:  # A database invariant violation must fail closed.
            raise RuntimeError(
                f"reservation conflict record disappeared for {config_hash}"
            )
        logger.info(
            "event=dedup_configuration_reused config_hash=%s status=%s",
            config_hash[:12],
            row["status"],
        )
        return Reservation(
            acquired=False,
            config_hash=config_hash,
            status=row["status"],
            owner=row["reservation_owner"],
            previous_result=_load_json(row["evaluation_result"]),
            error_message=row["error_message"],
        )

    def mark_evaluated(
        self,
        config_hash: str,
        result: Mapping[str, Any],
        *,
        owner: str,
    ) -> None:
        self._finish(
            config_hash,
            status="evaluated",
            result=result,
            error_message=None,
            owner=owner,
        )

    def mark_failed(
        self,
        config_hash: str,
        *,
        error_message: str,
        result: Mapping[str, Any] | None = None,
        owner: str,
    ) -> None:
        self._finish(
            config_hash,
            status="failed",
            result=result,
            error_message=error_message,
            owner=owner,
        )
        logger.warning(
            "event=dedup_configuration_failed config_hash=%s error=%s",
            config_hash[:12],
            error_message,
        )

    def import_evaluation_csv(
        self,
        csv_path: str | Path,
        *,
        schema: Mapping[str, Any],
        tuning_context: Mapping[str, Any] | None,
    ) -> dict[str, int]:
        """Idempotently import a compatible LASeR evaluation CSV."""
        path = Path(csv_path)
        summary = {"imported": 0, "updated": 0, "skipped": 0}
        if not path.exists() or path.stat().st_size == 0:
            return summary

        with path.open(newline="", encoding="utf-8") as csv_file:
            reader = csv.DictReader(csv_file)
            if not reader.fieldnames or not set(schema).issubset(reader.fieldnames):
                raise ValueError(
                    f"evaluation CSV does not contain this search space: {path}"
                )
            for row in reader:
                status = _historical_status(row.get("status"))
                if status is None:
                    summary["skipped"] += 1
                    continue
                try:
                    config = {
                        name: _parse_csv_parameter(row.get(name, ""), specification)
                        for name, specification in schema.items()
                    }
                except (TypeError, ValueError, json.JSONDecodeError):
                    summary["skipped"] += 1
                    continue
                result = _historical_result(row)
                action = self._import_record(
                    config,
                    tuning_context,
                    schema=schema,
                    status=status,
                    result=result,
                    error_message=row.get("error_message") or None,
                )
                summary[action] += 1

        logger.info(
            "event=dedup_history_imported csv_file=%s imported=%d updated=%d "
            "skipped=%d",
            path,
            summary["imported"],
            summary["updated"],
            summary["skipped"],
        )
        return summary

    def _finish(
        self,
        config_hash: str,
        *,
        status: str,
        result: Mapping[str, Any] | None,
        error_message: str | None,
        owner: str,
    ) -> None:
        if status not in {"evaluated", "failed"}:
            raise ValueError(f"unsupported terminal status {status!r}")
        result_json = serialize_canonical(result) if result is not None else None
        with self._connect() as connection:
            cursor = connection.execute(
                "UPDATE evaluations SET status = ?, evaluation_result = ?, "
                "error_message = ?, reservation_owner = NULL, "
                "reservation_expires_at = NULL, updated_at = ? "
                "WHERE config_hash = ? AND status = 'reserved' "
                "AND reservation_owner = ?",
                (
                    status,
                    result_json,
                    error_message,
                    time.time(),
                    config_hash,
                    owner,
                ),
            )
            if cursor.rowcount != 1:
                raise RuntimeError(
                    "evaluation reservation is no longer owned by this worker: "
                    f"{config_hash}"
                )

    def _import_record(
        self,
        config: Mapping[str, Any],
        tuning_context: Mapping[str, Any] | None,
        *,
        schema: Mapping[str, Any],
        status: str,
        result: Mapping[str, Any],
        error_message: str | None,
    ) -> str:
        canonical = canonicalize_config(config, schema=schema)
        config_hash = get_config_hash(canonical, tuning_context=tuning_context)
        now = time.time()
        with self._connect() as connection:
            cursor = connection.execute(
                "INSERT OR IGNORE INTO evaluations (config_hash, canonical_config, "
                "tuning_context, tuning_context_hash, status, evaluation_result, "
                "error_message, created_at, updated_at) VALUES (?, ?, ?, ?, ?, ?, "
                "?, ?, ?)",
                (
                    config_hash,
                    serialize_canonical(canonical),
                    serialize_canonical(tuning_context or {}),
                    get_context_hash(tuning_context),
                    status,
                    serialize_canonical(result),
                    error_message,
                    now,
                    now,
                ),
            )
            if cursor.rowcount == 1:
                return "imported"
            updated = connection.execute(
                "UPDATE evaluations SET status = ?, evaluation_result = ?, "
                "error_message = ?, reservation_owner = NULL, "
                "reservation_expires_at = NULL, updated_at = ? "
                "WHERE config_hash = ? AND (status = 'reserved' OR "
                "(status = 'failed' AND ? = 'evaluated'))",
                (
                    status,
                    serialize_canonical(result),
                    error_message,
                    now,
                    config_hash,
                    status,
                ),
            )
            return "updated" if updated.rowcount == 1 else "skipped"

    def _initialize(self) -> None:
        with self._connect() as connection:
            connection.executescript(
                """
                CREATE TABLE IF NOT EXISTS evaluations (
                    config_hash TEXT PRIMARY KEY,
                    canonical_config TEXT NOT NULL,
                    tuning_context TEXT NOT NULL,
                    tuning_context_hash TEXT NOT NULL,
                    status TEXT NOT NULL CHECK (
                        status IN ('reserved', 'evaluated', 'failed')
                    ),
                    evaluation_result TEXT,
                    error_message TEXT,
                    reservation_owner TEXT,
                    retry_count INTEGER NOT NULL DEFAULT 0,
                    reservation_expires_at REAL,
                    created_at REAL NOT NULL,
                    updated_at REAL NOT NULL
                );
                CREATE INDEX IF NOT EXISTS idx_evaluations_context_status
                    ON evaluations(tuning_context_hash, status);
                """
            )

    def _connect(self) -> sqlite3.Connection:
        connection = sqlite3.connect(
            self.db_path,
            timeout=self.busy_timeout_ms / 1000,
            isolation_level=None,
        )
        connection.row_factory = sqlite3.Row
        connection.execute(f"PRAGMA busy_timeout={self.busy_timeout_ms}")
        connection.execute("PRAGMA journal_mode=WAL")
        connection.execute("PRAGMA synchronous=NORMAL")
        return connection


def _load_json(value: str | None) -> dict[str, Any] | None:
    if not value:
        return None
    loaded = json.loads(value)
    return loaded if isinstance(loaded, dict) else {"value": loaded}


def _historical_status(value: str | None) -> str | None:
    normalized = str(value or "").strip().lower()
    if normalized in {"success", "evaluated"}:
        return "evaluated"
    if normalized in {"execution_failed", "failed", "timeout", "invalid"}:
        return "failed"
    return None


def _historical_result(row: Mapping[str, str]) -> dict[str, Any]:
    result: dict[str, Any] = {
        key: row.get(key)
        for key in ("config_id", "phase", "status", "error_message")
        if row.get(key) not in (None, "")
    }
    for key in ("iteration", "runtime_seconds", "speedup"):
        raw = row.get(key)
        if raw in (None, ""):
            continue
        try:
            result[key] = int(raw) if key == "iteration" else float(raw)
        except ValueError:
            result[key] = raw
    return result


def _parse_csv_parameter(raw: str, specification: Any) -> Any:
    spec = specification if isinstance(specification, Mapping) else {}
    values = spec.get("values")
    if isinstance(values, list):
        matches = [value for value in values if _csv_scalar(value) == raw]
        if len(matches) == 1:
            return matches[0]
        raise ValueError(f"CSV value {raw!r} is ambiguous or outside the domain")

    bounds = spec.get("range") or spec.get("bounds")
    if not isinstance(bounds, (list, tuple)) or len(bounds) != 2:
        return json.loads(raw)
    integer_domain = spec.get("subtype") in {"integer_range", "divisibility"}
    if integer_domain or all(isinstance(bound, int) for bound in bounds):
        return int(raw)
    return float(raw)


def _csv_scalar(value: Any) -> str:
    if value is None:
        return ""
    if isinstance(value, (dict, list, tuple)):
        return json.dumps(value, sort_keys=True)
    return str(value)
