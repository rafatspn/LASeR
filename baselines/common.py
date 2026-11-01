"""Shared configuration, evaluation, and result handling for baselines."""

from __future__ import annotations

import argparse
import copy
import csv
import logging
import math
import random
import shutil
from dataclasses import asdict, dataclass, field
from datetime import datetime, timezone
from pathlib import Path
from time import perf_counter
from typing import Any, Callable

import numpy as np
import yaml

from src.initialize import (
    baseline_run_arguments,
    collect_baseline_measurements,
    collect_configuration_runtime,
)


LOGGER = logging.getLogger("laser.baselines")
NONE_SENTINEL = "__NONE__"


def configure_logging() -> None:
    logging.basicConfig(
        level=logging.INFO,
        format="%(asctime)s | %(levelname)s | %(name)s | %(message)s",
    )


def load_app_config(path: str | Path) -> dict[str, Any]:
    config_path = Path(path).expanduser().resolve()
    with config_path.open(encoding="utf-8") as stream:
        config = yaml.safe_load(stream)
    if not isinstance(config, dict) or not isinstance(config.get("kernel"), dict):
        raise ValueError(f"{config_path} must contain a kernel mapping")
    parameters = config["kernel"].get("tuning_parameters")
    if not isinstance(parameters, dict) or not parameters:
        raise ValueError(f"{config_path} does not define tuning parameters")
    config["_config_path"] = str(config_path)
    return config


def parameter_domains(app_config: dict[str, Any]) -> dict[str, list[Any]]:
    domains: dict[str, list[Any]] = {}
    for name, spec in app_config["kernel"]["tuning_parameters"].items():
        values = spec.get("values")
        if values is None:
            bounds = spec.get("range")
            if not isinstance(bounds, list) or len(bounds) != 2:
                raise ValueError(f"tuning parameter {name!r} has no finite domain")
            step = int(spec.get("step") or 1)
            values = list(range(int(bounds[0]), int(bounds[1]) + 1, step))
        elif isinstance(values, dict):
            values = list(values.keys())
        else:
            values = list(values)
        if not values:
            raise ValueError(f"tuning parameter {name!r} has an empty domain")
        domains[name] = values
    return domains


def encode_value(value: Any) -> str:
    return NONE_SENTINEL if value is None else str(value)


def encoded_domains(
    domains: dict[str, list[Any]],
) -> tuple[dict[str, list[str]], dict[str, dict[str, Any]]]:
    encoded: dict[str, list[str]] = {}
    reverse: dict[str, dict[str, Any]] = {}
    for name, values in domains.items():
        reverse[name] = {}
        encoded[name] = []
        for value in values:
            key = encode_value(value)
            if key not in reverse[name]:
                encoded[name].append(key)
                reverse[name][key] = value
    return encoded, reverse


def normalize_value(value: Any) -> str:
    if value is None or value == "":
        return ""
    try:
        numeric = float(value)
    except (TypeError, ValueError):
        return str(value)
    if math.isnan(numeric):
        return ""
    return str(int(numeric)) if numeric.is_integer() else str(numeric)


def apply_dependencies(
    parameters: dict[str, Any], app_config: dict[str, Any]
) -> dict[str, Any]:
    normalized = dict(parameters)
    specs = app_config["kernel"]["tuning_parameters"]
    for name, spec in specs.items():
        dependency = spec.get("depends_on")
        if not isinstance(dependency, dict):
            continue
        controller = dependency.get("parameter")
        allowed = {
            item.strip()
            for item in str(dependency.get("condition", "")).split(" or ")
        }
        if controller and str(normalized.get(controller, "")) not in allowed:
            normalized[name] = None
    return normalized


_CONSTRAINT_GLOBALS = {
    "__builtins__": {},
    "abs": abs,
    "min": min,
    "max": max,
    "int": int,
    "float": float,
    "bool": bool,
}


def satisfies_constraints(
    parameters: dict[str, Any], app_config: dict[str, Any]
) -> bool:
    for constraint in app_config["kernel"].get("user_hard_constraints", []):
        constraint_type = constraint.get("type")
        if constraint_type == "expression":
            expression = constraint.get("constraint")
            if expression:
                try:
                    if not bool(eval(expression, _CONSTRAINT_GLOBALS, parameters)):
                        return False
                except Exception:
                    LOGGER.warning("Could not evaluate constraint %r", expression)
        elif constraint_type == "divisibility":
            name = constraint.get("parameter")
            divisor = constraint.get("must_divide")
            if name in parameters and divisor:
                try:
                    if int(parameters[name]) % int(divisor) != 0:
                        return False
                except (TypeError, ValueError, ZeroDivisionError):
                    pass
    return True


@dataclass
class Evaluation:
    eval_num: int
    config: dict[str, Any]
    runtime_seconds: float | None
    speedup: float
    status: str
    error_message: str | None
    best_speedup_so_far: float
    wallclock_seconds: float | None = None
    timestamp: str = ""


@dataclass
class BaselineResult:
    method: str
    kernel_name: str
    best_config: dict[str, Any]
    best_speedup: float
    optimal_speedup: float
    pct_of_optimal: float
    total_evaluations: int
    evaluations_to_95pct: int | None
    evaluations_to_99pct: int | None
    convergence_curve: list[float]
    runtime_seconds: float
    initialization_seconds: float
    main_loop_seconds: float
    evaluation_history: list[dict[str, Any]]
    run_args: dict[str, Any] = field(default_factory=dict)
    algorithm_metadata: dict[str, Any] = field(default_factory=dict)
    parameter_names: list[str] = field(default_factory=list)

    def save(self, output_dir: str | Path) -> Path:
        """Save evaluations using the same CSV schema as LASeR."""
        output = Path(output_dir)
        if output.suffix.lower() == ".csv":
            path = output
        else:
            timestamp = datetime.now(timezone.utc).strftime("%Y%m%d_%H%M%S_%f")
            path = output / self.kernel_name / f"{self.method}_{timestamp}.csv"
        path.parent.mkdir(parents=True, exist_ok=True)
        fieldnames = [
            "iteration",
            "phase",
            "config_id",
            *self.parameter_names,
            "runtime_seconds",
            "speedup",
            "status",
            "error_message",
            "wallclock_seconds",
            "timestamp",
        ]
        with path.open("x", newline="", encoding="utf-8") as stream:
            writer = csv.DictWriter(stream, fieldnames=fieldnames)
            writer.writeheader()
            for item in self.evaluation_history:
                config = item.get("config", {})
                evaluation = int(item.get("eval_num", 0))
                writer.writerow(
                    {
                        "iteration": max(evaluation - 1, 0),
                        "phase": self.method,
                        "config_id": (
                            f"{self.kernel_name}_{self.method}_{evaluation:04d}"
                        ),
                        **{name: config.get(name) for name in self.parameter_names},
                        "runtime_seconds": item.get("runtime_seconds"),
                        "speedup": item.get("speedup"),
                        "status": item.get("status", ""),
                        "error_message": item.get("error_message") or "",
                        "wallclock_seconds": item.get("wallclock_seconds"),
                        "timestamp": item.get("timestamp", ""),
                    }
                )
        return path.resolve()


class Evaluator:
    """Evaluate baseline proposals live or against a LASeR evaluation CSV."""

    def __init__(
        self,
        app_config: dict[str, Any],
        compiler: str = "gcc",
        csv_path: str | None = None,
        baseline_runtime: float | None = None,
    ) -> None:
        started = perf_counter()
        self.app_config = app_config
        self.domains = parameter_domains(app_config)
        self.parameter_names = list(self.domains)
        self.compiler = shutil.which(compiler) or compiler
        # Applications measured exhaustively ahead of time name their results
        # in kernel.execution.results_csv; read outcomes from it, never run.
        configured_csv = (app_config["kernel"].get("execution") or {}).get("results_csv")
        if not csv_path and configured_csv:
            csv_path = str(
                configured_csv
                if Path(configured_csv).is_absolute()
                else Path(__file__).resolve().parent.parent / configured_csv
            )
        self.csv_path = csv_path
        self._csv_index: dict[tuple[str, ...], dict[str, str]] = {}
        self.optimal_speedup = 0.0

        if csv_path:
            with Path(csv_path).open(newline="", encoding="utf-8-sig") as stream:
                rows = list(csv.DictReader(stream))
            for row in rows:
                key = tuple(normalize_value(row.get(name)) for name in self.parameter_names)
                self._csv_index[key] = row
                try:
                    status = row.get("status") or row.get("compilation_status") or "success"
                    if status == "success":
                        self.optimal_speedup = max(
                            self.optimal_speedup, float(row.get("speedup") or 0.0)
                        )
                except ValueError:
                    pass
            if not self._csv_index:
                raise ValueError(f"offline CSV has no rows: {csv_path}")
            self.baseline_runtime = baseline_runtime
        else:
            self.baseline_runtime = baseline_runtime or self._measure_baseline()
            if not self.baseline_runtime or self.baseline_runtime <= 0:
                raise RuntimeError("failed to measure the reference baseline runtime")
        self.initialization_seconds = perf_counter() - started

    def _measure_baseline(self) -> float | None:
        kernel = self.app_config["kernel"]
        source = kernel["source"]
        execution = kernel.get("execution", {})
        runtime, _ = collect_baseline_measurements(
            source_file=source["file"],
            compile_flags=execution.get(
                "baseline_compile_flags", source.get("compile_flags", [])
            ),
            include_dirs=source.get("include_dirs", []),
            run_args=baseline_run_arguments(execution),
            environment=execution.get("baseline_env", {}),
            compiler=self.compiler,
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

    def evaluate(
        self,
        parameters: dict[str, Any],
        timeout_seconds: float | None = None,
    ) -> tuple[float | None, float, str, str | None]:
        parameters = apply_dependencies(parameters, self.app_config)
        if not satisfies_constraints(parameters, self.app_config):
            return None, 0.0, "constraint_violated", "hard constraint violated"

        if self.csv_path:
            key = tuple(normalize_value(parameters.get(name)) for name in self.parameter_names)
            row = self._csv_index.get(key)
            if row is None:
                return None, 0.0, "not_found", "configuration not present in CSV"
            status = row.get("status") or row.get("compilation_status") or "success"
            if status not in {"success", "ok"}:
                return None, 0.0, status, row.get("error_message") or None
            try:
                runtime = float(row["runtime_seconds"]) if row.get("runtime_seconds") else None
                return runtime, float(row.get("speedup") or 0.0), "success", None
            except (TypeError, ValueError) as error:
                return None, 0.0, "invalid_csv_row", str(error)

        runtime_config = self.app_config
        if timeout_seconds is not None:
            runtime_config = copy.deepcopy(self.app_config)
            runtime_config["kernel"].setdefault("execution", {})[
                "timeout_seconds"
            ] = timeout_seconds
        runtime = collect_configuration_runtime(
            app_config=runtime_config,
            parameters=parameters,
            compiler=self.compiler,
        )
        if runtime is None or runtime <= 0:
            return None, 0.0, "execution_failed", "compilation or execution failed"
        return runtime, float(self.baseline_runtime / runtime), "success", None


class SearchState:
    def __init__(self, evaluator: Evaluator, budget: int) -> None:
        if budget < 1:
            raise ValueError("budget must be at least one")
        self.evaluator = evaluator
        self.budget = budget
        self.started = perf_counter()
        self.loop_started: float | None = None
        self.best_speedup = 0.0
        self.best_config: dict[str, Any] = {}
        self.history: list[Evaluation] = []
        self.algorithm_metadata: dict[str, Any] = {}

    @property
    def exhausted(self) -> bool:
        return len(self.history) >= self.budget

    def evaluate(
        self,
        parameters: dict[str, Any],
        timeout_seconds: float | None = None,
    ) -> Evaluation:
        if self.exhausted:
            raise RuntimeError("evaluation budget exhausted")
        if self.loop_started is None:
            self.loop_started = perf_counter()
        normalized = apply_dependencies(parameters, self.evaluator.app_config)
        runtime, speedup, status, error = self.evaluator.evaluate(
            normalized,
            timeout_seconds=timeout_seconds,
        )
        if speedup > self.best_speedup:
            self.best_speedup = speedup
            self.best_config = dict(normalized)
        evaluation = Evaluation(
            eval_num=len(self.history) + 1,
            config=dict(normalized),
            runtime_seconds=runtime,
            speedup=speedup,
            status=status,
            error_message=error,
            best_speedup_so_far=self.best_speedup,
            # Same clock as BaselineResult.runtime_seconds: includes baseline
            # measurement/initialization so it is comparable with LASeR.
            wallclock_seconds=(
                perf_counter() - self.started + self.evaluator.initialization_seconds
            ),
            timestamp=datetime.now(timezone.utc).isoformat(),
        )
        self.history.append(evaluation)
        LOGGER.info(
            "method evaluation=%d/%d speedup=%.4f best=%.4f status=%s",
            len(self.history), self.budget, speedup, self.best_speedup, status,
        )
        return evaluation

    def result(self, method: str, run_args: dict[str, Any] | None = None) -> BaselineResult:
        ended = perf_counter()
        optimal = self.evaluator.optimal_speedup or self.best_speedup
        curve = [item.best_speedup_so_far for item in self.history]

        def threshold_evaluation(fraction: float) -> int | None:
            threshold = fraction * optimal
            return next(
                (index for index, value in enumerate(curve, start=1) if value >= threshold),
                None,
            ) if optimal > 0 else None

        loop_started = self.loop_started or ended
        return BaselineResult(
            method=method,
            kernel_name=str(self.evaluator.app_config["kernel"].get("name", "unknown")),
            best_config=self.best_config,
            best_speedup=self.best_speedup,
            optimal_speedup=optimal,
            pct_of_optimal=(100.0 * self.best_speedup / optimal) if optimal else 0.0,
            total_evaluations=len(self.history),
            evaluations_to_95pct=threshold_evaluation(0.95),
            evaluations_to_99pct=threshold_evaluation(0.99),
            convergence_curve=curve,
            runtime_seconds=ended - self.started + self.evaluator.initialization_seconds,
            initialization_seconds=self.evaluator.initialization_seconds,
            main_loop_seconds=ended - loop_started,
            evaluation_history=[asdict(item) for item in self.history],
            run_args=run_args or {},
            algorithm_metadata=self.algorithm_metadata,
            parameter_names=list(self.evaluator.parameter_names),
        )


def add_common_arguments(parser: argparse.ArgumentParser) -> argparse.ArgumentParser:
    parser.add_argument("--app-config", required=True, metavar="PATH")
    parser.add_argument("--budget", type=int, default=50, metavar="N")
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument(
        "--output",
        default="results",
        metavar="PATH",
        help=(
            "CSV output path, or results root where "
            "<benchmark>/<tuner>_<timestamp>.csv is created."
        ),
    )
    parser.add_argument("--compiler", default="gcc")
    parser.add_argument(
        "--csv", default=None, metavar="PATH",
        help="Use an existing LASeR evaluation CSV instead of live execution.",
    )
    parser.add_argument(
        "--baseline-runtime", type=float, default=None, metavar="SECONDS",
        help="Use a known reference runtime instead of measuring it.",
    )
    return parser


def make_evaluator(args: argparse.Namespace) -> tuple[dict[str, Any], Evaluator]:
    app_config = load_app_config(args.app_config)
    evaluator = Evaluator(
        app_config=app_config,
        compiler=args.compiler,
        csv_path=args.csv,
        baseline_runtime=args.baseline_runtime,
    )
    random.seed(args.seed)
    # OpenTuner's particle-swarm operators draw from numpy's global RNG.
    np.random.seed(args.seed)
    return app_config, evaluator


def run_cli(
    args: argparse.Namespace,
    method: str,
    runner: Callable[[argparse.Namespace, dict[str, Any], Evaluator], SearchState],
) -> int:
    configure_logging()
    try:
        app_config, evaluator = make_evaluator(args)
        state = runner(args, app_config, evaluator)
        result = state.result(method, vars(args))
        path = result.save(args.output)
    except (ImportError, RuntimeError, ValueError, OSError) as error:
        LOGGER.exception("%s baseline failed: %s", method, error)
        return 1
    LOGGER.info(
        "%s finished: evaluations=%d best_speedup=%.4f output=%s",
        method, result.total_evaluations, result.best_speedup, path,
    )
    return 0
