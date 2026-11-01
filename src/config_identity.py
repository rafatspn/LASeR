"""Deterministic identities for LASeR tuning configurations.

Configuration values keep their JSON types: integers, floats, booleans, and
strings are never coerced into one another.  Tuples are normalized to JSON
arrays, mapping keys must be strings, and only schema entries with an explicit
``default`` are filled when absent from a configuration.
"""

from __future__ import annotations

import hashlib
import json
import math
from pathlib import Path
from typing import Any, Mapping


IDENTITY_VERSION = 1


def canonicalize_config(
    config: Mapping[str, Any],
    schema: Mapping[str, Any] | None = None,
) -> dict[str, Any]:
    """Return a JSON-compatible, deterministically ordered configuration."""
    if not isinstance(config, Mapping):
        raise TypeError("configuration must be a mapping")

    expanded = dict(config)
    if schema is not None:
        if not isinstance(schema, Mapping):
            raise TypeError("configuration schema must be a mapping")
        for parameter, specification in schema.items():
            if (
                parameter not in expanded
                and isinstance(specification, Mapping)
                and "default" in specification
            ):
                expanded[parameter] = specification["default"]

    return _canonicalize_mapping(expanded, path="configuration")


def canonicalize_value(value: Any, *, path: str = "value") -> Any:
    """Normalize nested JSON-like data without changing scalar semantics."""
    if value is None or isinstance(value, (str, bool, int)):
        return value
    if isinstance(value, float):
        if not math.isfinite(value):
            raise ValueError(f"{path} contains a non-finite float")
        return value
    if isinstance(value, Mapping):
        return _canonicalize_mapping(value, path=path)
    if isinstance(value, (list, tuple)):
        return [
            canonicalize_value(item, path=f"{path}[{index}]")
            for index, item in enumerate(value)
        ]
    raise TypeError(
        f"{path} contains unsupported value type {type(value).__name__}"
    )


def serialize_canonical(value: Any) -> str:
    """Serialize canonical data using a stable, compact JSON representation."""
    canonical = canonicalize_value(value)
    return json.dumps(
        canonical,
        sort_keys=True,
        separators=(",", ":"),
        ensure_ascii=False,
        allow_nan=False,
    )


def build_tuning_identity(
    config: Mapping[str, Any],
    tuning_context: Mapping[str, Any] | None = None,
    schema: Mapping[str, Any] | None = None,
) -> dict[str, Any]:
    """Build the exact JSON object whose serialization is hashed."""
    return {
        "identity_version": IDENTITY_VERSION,
        "tuning_context": canonicalize_value(tuning_context or {}),
        "configuration": canonicalize_config(config, schema=schema),
    }


def get_config_hash(
    config: Mapping[str, Any],
    tuning_context: Mapping[str, Any] | None = None,
    schema: Mapping[str, Any] | None = None,
) -> str:
    """Return the SHA-256 hash of the deterministic experiment identity."""
    serialized = serialize_canonical(
        build_tuning_identity(config, tuning_context=tuning_context, schema=schema)
    )
    return hashlib.sha256(serialized.encode("utf-8")).hexdigest()


def get_context_hash(tuning_context: Mapping[str, Any] | None = None) -> str:
    """Return a stable context-only hash used for indexed context counts."""
    serialized = serialize_canonical(tuning_context or {})
    return hashlib.sha256(serialized.encode("utf-8")).hexdigest()


def build_tuning_context(
    app_config: Mapping[str, Any],
    hardware: Mapping[str, Any],
    *,
    compiler: str,
    source_code: Mapping[str, str] | None = None,
) -> dict[str, Any]:
    """Select stable fields that determine the benchmark experiment.

    Source content hashes make edits at the same path a new workload.  The
    execution section is restricted to inputs and compile/run behavior; output
    artifact names, logs, timestamps, and other run-local metadata are omitted.
    """
    kernel = _as_mapping(app_config.get("kernel"))
    source = _as_mapping(kernel.get("source"))
    execution = _as_mapping(kernel.get("execution"))
    tuning = _as_mapping(kernel.get("tuning"))
    deduplication = _as_mapping(kernel.get("deduplication"))
    source_hashes = {
        str(name): hashlib.sha256(text.encode("utf-8")).hexdigest()
        for name, text in (source_code or {}).items()
    }
    compiler_name = Path(str(compiler)).name

    execution_keys = (
        "parameter_passing",
        "env_var_parameters",
        "compiler_flag_parameters",
        "compiler_flag_map",
        "cli_arg_parameters",
        "cli_flag_map",
        "fixed_env",
        "clear_env_prefix",
        "timed_runs",
        "warmup_runs",
        "timeout_seconds",
        "timing_method",
        "timing_pattern",
        "timing_unit",
    )
    run_args = list(execution.get("run_args", []))
    ignored_run_arg_indices = {
        index
        for index in deduplication.get("ignored_run_arg_indices", [])
        if isinstance(index, int) and not isinstance(index, bool)
    }
    identity_run_args = [
        argument
        for index, argument in enumerate(run_args)
        if index not in ignored_run_arg_indices
    ]
    configured_source_files = source.get("file", [])
    if isinstance(configured_source_files, str):
        configured_source_files = [configured_source_files]
    stable_source_names = (
        sorted(source_hashes)
        if source_hashes
        else sorted(Path(str(path)).name for path in configured_source_files)
    )
    return canonicalize_value(
        {
            "context_version": 1,
            "workload": {
                "name": kernel.get("name"),
                "category": kernel.get("category"),
                "tuning_type": tuning.get("type"),
                "backend": tuning.get("backend"),
                "language": tuning.get("language"),
                "source_files": stable_source_names,
                "source_content_sha256": source_hashes,
                "base_compile_flags": source.get("compile_flags", []),
                "include_directories": [
                    Path(str(path)).name
                    for path in source.get("include_dirs", [])
                ],
            },
            "input_and_execution": {
                **{
                    key: execution[key] for key in execution_keys if key in execution
                },
                "run_args": identity_run_args,
            },
            "target": {
                "hardware": hardware,
                "compiler_executable": compiler_name,
                "compiler_version": hardware.get("compiler_version"),
                "openmp_version": hardware.get("openmp_version"),
            },
        }
    )


def _canonicalize_mapping(value: Mapping[str, Any], *, path: str) -> dict[str, Any]:
    for key in value:
        if not isinstance(key, str):
            raise TypeError(f"{path} contains non-string mapping key {key!r}")
    return {
        key: canonicalize_value(value[key], path=f"{path}.{key}")
        for key in sorted(value)
    }


def _as_mapping(value: Any) -> Mapping[str, Any]:
    return value if isinstance(value, Mapping) else {}
