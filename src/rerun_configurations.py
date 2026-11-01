"""Re-measure the configurations of an earlier LASeR run, with no LLM calls.

Reads a LASeR evaluation CSV, re-measures the baseline exactly as LASeR's
initialization does, then rebuilds and times every configuration in the
original order with LASeR's own execution path (collect_configuration_runtime:
same compile flags, run arguments, environment, warmup/timed runs, timeout).
Only initialize.py's build-and-time functions are used; no agent is imported.

    python src/rerun_configurations.py --app_config config/hypre.yaml \
        --input results/hypre/laser_gpt-oss-120b_....csv \
        --output results/hypre/rerun/laser_gpt-oss-120b_..._rerun.csv
"""

from __future__ import annotations

import argparse
import csv
import shutil
import sys
from datetime import datetime, timezone
from pathlib import Path
from time import perf_counter
from typing import Any

import yaml

from initialize import (
    baseline_run_arguments,
    collect_baseline_measurements,
    collect_configuration_runtime,
)


def _domain_value(name: str, text: str, specification: dict[str, Any]) -> Any:
    """Map a CSV cell back to the exact YAML domain value LASeR evaluated."""
    values = specification.get("values")
    if isinstance(values, list):
        matches = [value for value in values if str(value) == text]
        if not matches:
            raise ValueError(f"{name}={text!r} is not in the declared domain {values}")
        return matches[0]
    number = float(text)
    return int(number) if number.is_integer() else number


def measure_baseline(app_config: dict[str, Any], compiler: str) -> float | None:
    """Baseline runtime, measured exactly as LASeR's initialization does."""
    kernel = app_config["kernel"]
    source = kernel["source"]
    execution = kernel.get("execution", {})
    runtime, _ = collect_baseline_measurements(
        source_file=source["file"],
        compile_flags=execution.get("baseline_compile_flags", source.get("compile_flags", [])),
        include_dirs=source.get("include_dirs", []),
        run_args=baseline_run_arguments(execution),
        environment=execution.get("baseline_env", {}),
        compiler=compiler,
        baseline_runs=execution.get("baseline_runs", 1),
        warmup_runs=execution.get("warmup_runs", 0),
        timeout_seconds=execution.get("timeout_seconds", 120),
        timing_method=execution.get("timing_method", "internal"),
        timing_pattern=execution.get("timing_pattern"),
        timing_unit=execution.get("timing_unit", "seconds"),
        fixed_environment=execution.get("fixed_env", {}),
        clear_environment_prefix=execution.get("clear_env_prefix"),
        collect_performance_counters=False,
    )
    return runtime


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--app_config", required=True)
    parser.add_argument("--input", required=True, help="LASeR evaluation CSV to replay")
    parser.add_argument("--output", required=True, help="CSV for the new measurements")
    parser.add_argument("--compiler", default="gcc")
    args = parser.parse_args(argv)

    with open(args.app_config, encoding="utf-8") as stream:
        app_config = yaml.safe_load(stream)
    parameter_space = app_config["kernel"]["tuning_parameters"]
    names = list(parameter_space)
    compiler = shutil.which(args.compiler) or args.compiler

    with open(args.input, newline="", encoding="utf-8") as stream:
        rows = list(csv.DictReader(stream))
    print(f"event=rerun_started input={args.input} configurations={len(rows)} "
          f"compiler={compiler}", flush=True)

    started = perf_counter()
    baseline = measure_baseline(app_config, compiler)
    print(f"event=baseline_measured runtime_seconds={baseline}", flush=True)
    if not baseline or baseline <= 0:
        print("event=rerun_failed reason=baseline_measurement_failed", flush=True)
        return 1

    output = Path(args.output)
    output.parent.mkdir(parents=True, exist_ok=True)
    fieldnames = [
        "iteration", "phase", "config_id", *names,
        "original_runtime_seconds", "original_speedup", "original_status",
        "baseline_runtime_seconds", "runtime_seconds", "speedup", "status",
        "error_message", "wallclock_seconds", "timestamp",
    ]
    with output.open("w", newline="", encoding="utf-8") as stream:
        writer = csv.DictWriter(stream, fieldnames=fieldnames)
        writer.writeheader()
        for index, row in enumerate(rows, 1):
            parameters = {
                name: _domain_value(name, row[name], parameter_space[name])
                for name in names
            }
            error = ""
            try:
                runtime = collect_configuration_runtime(app_config, parameters, compiler)
            except (KeyError, TypeError, ValueError) as exc:
                runtime, error = None, str(exc)
            if runtime is not None and runtime > 0:
                status, speedup = "success", baseline / runtime
            else:
                status, speedup = "execution_failed", None
                error = error or "Configuration compilation or execution failed"
            writer.writerow({
                "iteration": row.get("iteration", ""),
                "phase": row.get("phase", ""),
                "config_id": row.get("config_id", ""),
                **{name: row[name] for name in names},
                "original_runtime_seconds": row.get("runtime_seconds", ""),
                "original_speedup": row.get("speedup", ""),
                "original_status": row.get("status", ""),
                "baseline_runtime_seconds": baseline,
                "runtime_seconds": "" if runtime is None else runtime,
                "speedup": "" if speedup is None else speedup,
                "status": status,
                "error_message": error,
                "wallclock_seconds": perf_counter() - started,
                "timestamp": datetime.now(timezone.utc).isoformat(),
            })
            stream.flush()
            print(f"event=configuration_measured index={index}/{len(rows)} "
                  f"config_id={row.get('config_id')} status={status} "
                  f"runtime_seconds={runtime} speedup={speedup} "
                  f"original_status={row.get('status')} "
                  f"original_speedup={row.get('speedup')}", flush=True)

    print(f"event=rerun_completed output={output} "
          f"elapsed_seconds={perf_counter() - started:.1f}", flush=True)
    return 0


if __name__ == "__main__":
    sys.exit(main())
