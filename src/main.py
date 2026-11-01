from __future__ import annotations

import argparse
import csv
import json
import logging
import math
import os
import shutil
import uuid
from collections.abc import Callable
from datetime import datetime, timezone
from functools import wraps
from pathlib import Path
from time import perf_counter
from typing import Any, Optional, TypedDict

from langgraph.graph import END, START, StateGraph

from analysis import analyze_parameters
from agent_tools import CandidateValidationTool
from code_site_extraction import extract_code_sites
from config_identity import build_tuning_context
from controlled_escape_agent import (
    ControlledEscapeAgent,
    EscapeDirectionsExhausted,
    stagnation_assessment,
)
from guardrail_agent import (
    generate_guardrails,
    contract_soft_guardrails_after_failed_escape,
    expand_soft_guardrails_from_escape,
    update_hard_guardrails_from_failures,
    update_soft_guardrails_from_trends,
)
from logging_utils import LOGGER_NAME, configure_logger
from evaluation_store import EvaluationStore, Reservation
from results_table import results_table_for
from synthesis import SynthesisError, placeholder_synthesis, synthesize_parameters
from tuning_agent import TuningAgent
from soft_guardrails import finite_speedup, has_enforceable_soft_guardrail
from initialize import (
    baseline_run_arguments,
    collect_baseline_measurements,
    collect_configuration_runtime,
    generate_compiler_details,
    get_hardware_details,
    get_search_space_size,
    read_source_codes,
    read_yaml_file,
)


logger = logging.getLogger(LOGGER_NAME)

# Graph nodes whose cumulative time is written to every evaluation CSV row.
TIMED_NODES = (
    "initialization",
    "code_site_extraction",
    "analysis_and_synthesis",
    "guardrail",
    "tuning",
    "trend_analysis",
    "hard_guardrail_update",
    "soft_guardrail_update",
    "controlled_escape",
    "orchestrator",
)

# Start of the current tuning run; reset by main() so per-evaluation wall-clock
# times cover initialization, LLM calls, and execution.
_RUN_STARTED = perf_counter()
_TIMING_RECORDER: TimingRecorder | None = None


def _stamp_wallclock(configuration: dict[str, Any]) -> None:
    """Record when an evaluation finished, relative to the run start."""
    configuration["wallclock_seconds"] = perf_counter() - _RUN_STARTED
    configuration["timestamp"] = datetime.now(timezone.utc).isoformat()
    if _TIMING_RECORDER is not None:
        configuration["node_seconds"] = _TIMING_RECORDER.node_time_snapshot()


class TimingRecorder:
    """Collect wall-clock timing for a complete graph run and each node call."""

    def __init__(self) -> None:
        self.started_at_utc = datetime.now(timezone.utc).isoformat()
        self._started = perf_counter()
        self.completed_at_utc: str | None = None
        self.overall_elapsed_seconds: float | None = None
        self.status = "running"
        self.node_invocations: list[dict[str, Any]] = []
        self._node_totals: dict[str, float] = {}
        self._active_node: tuple[str, float] | None = None

    def start_node(self, node: str) -> None:
        self._active_node = (node, perf_counter())

    def node_time_snapshot(self) -> dict[str, float]:
        """Cumulative seconds per node, including the in-progress node."""
        totals = dict(self._node_totals)
        if self._active_node is not None:
            node, started = self._active_node
            totals[node] = totals.get(node, 0.0) + perf_counter() - started
        return totals

    def record_node(
        self,
        *,
        node: str,
        elapsed_seconds: float,
        status: str,
        iteration: int | None,
        error: str = "",
    ) -> None:
        self._node_totals[node] = self._node_totals.get(node, 0.0) + elapsed_seconds
        self._active_node = None
        self.node_invocations.append(
            {
                "sequence": len(self.node_invocations) + 1,
                "node": node,
                "iteration": iteration,
                "status": status,
                "elapsed_seconds": elapsed_seconds,
                "error": error,
            }
        )

    def finish(self, status: str) -> None:
        self.status = status
        self.overall_elapsed_seconds = perf_counter() - self._started
        self.completed_at_utc = datetime.now(timezone.utc).isoformat()

    def report(self) -> dict[str, Any]:
        summaries: dict[str, dict[str, Any]] = {}
        for invocation in self.node_invocations:
            node = invocation["node"]
            summary = summaries.setdefault(
                node,
                {
                    "call_count": 0,
                    "completed_calls": 0,
                    "failed_calls": 0,
                    "total_elapsed_seconds": 0.0,
                },
            )
            summary["call_count"] += 1
            summary["completed_calls"] += invocation["status"] == "completed"
            summary["failed_calls"] += invocation["status"] == "failed"
            summary["total_elapsed_seconds"] += invocation["elapsed_seconds"]
        return {
            "schema_version": 1,
            "status": self.status,
            "started_at_utc": self.started_at_utc,
            "completed_at_utc": self.completed_at_utc,
            "overall_elapsed_seconds": self.overall_elapsed_seconds,
            "node_summary": summaries,
            "node_invocations": self.node_invocations,
        }

    def save(self, path: str | Path) -> None:
        output_path = Path(path)
        output_path.parent.mkdir(parents=True, exist_ok=True)
        temporary_path = output_path.with_name(
            f".{output_path.name}.{uuid.uuid4().hex}.tmp"
        )
        temporary_path.write_text(
            json.dumps(self.report(), indent=2, sort_keys=True) + "\n",
            encoding="utf-8",
        )
        temporary_path.replace(output_path)


def _serialize_csv_value(value: Any) -> Any:
    """Return a stable CSV representation for scalar or structured values."""
    if value is None:
        return ""
    if isinstance(value, (dict, list, tuple)):
        return json.dumps(value, sort_keys=True)
    return value


def save_tuning_configurations(
    csv_path: str | Path,
    configurations: list[dict[str, Any]],
    parameter_names: list[str],
    iteration: int,
    phase: str,
) -> None:
    """Append a tuning batch and its measured results to a CSV file."""
    if not configurations:
        return

    output_path = Path(csv_path)
    output_path.parent.mkdir(parents=True, exist_ok=True)
    fieldnames = [
        "iteration",
        "phase",
        "config_id",
        *parameter_names,
        "runtime_seconds",
        "speedup",
        "status",
        "error_message",
        "wallclock_seconds",
        "timestamp",
        *(f"{node}_seconds" for node in TIMED_NODES),
    ]
    file_has_content = output_path.exists() and output_path.stat().st_size > 0

    if file_has_content:
        with output_path.open(newline="", encoding="utf-8") as csv_file:
            existing_header = next(csv.reader(csv_file), [])
        if existing_header != fieldnames:
            raise ValueError(
                f"Evaluation CSV header does not match this search space: "
                f"{output_path}"
            )

    with output_path.open("a", newline="", encoding="utf-8") as csv_file:
        writer = csv.DictWriter(csv_file, fieldnames=fieldnames)
        if not file_has_content:
            writer.writeheader()
        for configuration in configurations:
            parameters = configuration.get("parameters", {})
            writer.writerow(
                {
                    "iteration": iteration,
                    "phase": phase,
                    "config_id": configuration.get("config_id", ""),
                    **{
                        parameter_name: _serialize_csv_value(
                            parameters.get(parameter_name)
                        )
                        for parameter_name in parameter_names
                    },
                    "runtime_seconds": _serialize_csv_value(
                        configuration.get("runtime_seconds")
                    ),
                    "speedup": _serialize_csv_value(
                        configuration.get("speedup")
                    ),
                    "status": configuration.get("status", ""),
                    "error_message": configuration.get("error_message") or "",
                    "wallclock_seconds": _serialize_csv_value(
                        configuration.get("wallclock_seconds")
                    ),
                    "timestamp": configuration.get("timestamp", ""),
                    **{
                        f"{node}_seconds": _serialize_csv_value(
                            configuration.get("node_seconds", {}).get(node, 0.0)
                            if "node_seconds" in configuration
                            else None
                        )
                        for node in TIMED_NODES
                    },
                }
            )

    logger.info(
        "event=evaluations_saved csv_file=%s iteration=%d phase=%s count=%d",
        output_path,
        iteration,
        phase,
        len(configurations),
    )


def resolve_max_tuning_iterations(
    kernel_config: dict[str, Any],
    cli_value: int | None,
) -> int:
    """Resolve iteration count from CLI, then YAML, then the default of five."""
    configured = kernel_config.get("tuning", {}).get("iterations", 5)
    raw_value = cli_value if cli_value is not None else configured
    try:
        iterations = int(raw_value)
    except (TypeError, ValueError) as error:
        raise ValueError(
            "tuning iteration count must be a positive integer"
        ) from error
    if iterations < 1:
        raise ValueError("tuning iteration count must be at least 1")
    return iterations


class GraphState(TypedDict):
    message: str
    app_config: dict
    source_code: dict[str, str]
    hardware: dict[str, Any]
    metadata: dict[str, Any]
    tuning_parameters: list[str]
    search_space: dict[str, Any]
    search_space_size: int
    compiler_report: str
    perf_stat: str
    baseline_runtime: Optional[float]
    code_sites: dict[str, Any]
    analysis: dict[str, Any]
    synthesis: dict[str, Any]
    guardrails: dict[str, Any]
    tuning: dict[str, Any]
    evaluation_history: list[dict[str, Any]]
    trend_analysis: dict[str, Any]
    hard_guardrail_decision: dict[str, Any]
    soft_guardrail_decision: dict[str, Any]
    iteration: int
    max_iterations: int
    evaluation_budget: int
    trend_window: int
    controlled_escape: dict[str, Any]
    controlled_escape_enabled: bool
    stagnation_window: int
    escape_improvement_threshold: float
    max_escape_attempts: int
    max_expansion_steps: int
    evaluation_csv_path: str
    evaluation_db_path: str
    tuning_context: dict[str, Any]
    reservation_timeout_seconds: float


def start_node(state: GraphState) -> GraphState:
    message = "Tuning Started"
    logger.info("event=tuning_started")
    return {"message": message}


def initialization_node(state: GraphState) -> GraphState:
    start_time = perf_counter()
    try:
        app_config = read_yaml_file(args.app_config)
        kernel_config = app_config["kernel"]
        source_config = kernel_config["source"]
        source_code = read_source_codes(source_config["file"])
        execution_cfg = kernel_config.get("execution", {})
        compiler_flags = execution_cfg.get(
            "baseline_compile_flags",
            source_config.get("compile_flags", []),
        )
        # Prefer CLI `--compiler` if provided, otherwise app config, default to 'gcc'
        compiler_bin = args.__dict__.get("compiler") or execution_cfg.get("compiler", "gcc")
        # Resolve to absolute path when possible
        compiler_bin = shutil.which(compiler_bin) or compiler_bin
        logger.info("event=compiler_selected compiler=%s", compiler_bin)
        # Applications measured exhaustively ahead of time (results_csv) are
        # never compiled or run here; outcomes are looked up per configuration.
        results_table = results_table_for(app_config)
        if results_table is not None:
            logger.info(
                "event=results_csv_configured path=%s configurations=%d",
                results_table.path,
                len(results_table._rows),
            )
            compiler_report = ""
        else:
            compiler_report = generate_compiler_details(
                source_file=source_config["file"],
                compile_flags=compiler_flags,
                include_dirs=source_config.get("include_dirs", []),
                compiler=compiler_bin,
            )
        if args.tuning_type == "online" and results_table is None:
            baseline_runtime, perf_stat = collect_baseline_measurements(
                source_file=source_config["file"],
                compile_flags=compiler_flags,
                include_dirs=source_config.get("include_dirs", []),
                run_args=baseline_run_arguments(execution_cfg),
                environment=execution_cfg.get("baseline_env", {}),
                compiler=compiler_bin,
                baseline_runs=execution_cfg.get("baseline_runs", 1),
                warmup_runs=execution_cfg.get("warmup_runs", 0),
                timeout_seconds=execution_cfg.get("timeout_seconds", 120),
                timing_method=execution_cfg.get("timing_method", "internal"),
                timing_pattern=execution_cfg.get("timing_pattern"),
                timing_unit=execution_cfg.get("timing_unit", "seconds"),
                fixed_environment=execution_cfg.get("fixed_env", {}),
                clear_environment_prefix=execution_cfg.get("clear_env_prefix"),
            )
            hardware = get_hardware_details()
            hardware_source = "detected"
        else:
            baseline_runtime = None
            perf_stat = ""
            hardware = kernel_config["hardware"]
            hardware_source = "app_config"
        metadata = kernel_config["tuning"]
        escape_enabled = bool(metadata.get("controlled_escape", True)) and not bool(
            getattr(args, "disable_controlled_escape", False)
        )
        search_space = kernel_config["tuning_parameters"]
        search_space_size = get_search_space_size(search_space)
        tuning_parameters = list(search_space.keys())
        tuning_context = build_tuning_context(
            app_config,
            hardware,
            compiler=compiler_bin,
            source_code=source_code,
        )
        evaluation_db_path = str(
            getattr(args, "evaluation_db", None)
            or Path(__file__).resolve().parent.parent
            / "results"
            / "evaluations.db"
        )
        evaluation_store = EvaluationStore(evaluation_db_path)
        migration_paths = list(getattr(args, "import_evaluation_csv", []) or [])
        evaluation_csv_path = getattr(args, "evaluation_csv", "")
        if evaluation_csv_path and Path(evaluation_csv_path).exists():
            migration_paths.append(evaluation_csv_path)
        for history_path in dict.fromkeys(migration_paths):
            evaluation_store.import_evaluation_csv(
                history_path,
                schema=search_space,
                tuning_context=tuning_context,
            )

        logger.info("event=configuration_loaded path=%s", args.app_config)
        logger.info(
            "event=source_code_loaded source_code_keys=%s",
            sorted(source_code),
        )
        logger.info(
            "event=compiler_report_generated character_count=%d",
            len(compiler_report),
        )
        logger.info(
            "event=perf_stat_collected character_count=%d",
            len(perf_stat),
        )
        if baseline_runtime is None:
            logger.info("event=baseline_runtime_unavailable")
        else:
            logger.info(
                "event=baseline_runtime_measured elapsed_seconds=%.6f",
                baseline_runtime,
            )
        logger.info(
            "event=hardware_loaded source=%s hardware_keys=%s",
            hardware_source,
            sorted(hardware.keys()),
        )
        logger.info(
            "event=tuning_configuration_loaded metadata_keys=%s "
            "tuning_parameters=%s search_space_size=%d",
            sorted(metadata.keys()),
            tuning_parameters,
            search_space_size,
        )
        return {
            "message": "Initialization completed",
            "app_config": app_config,
            "source_code": source_code,
            "hardware": hardware,
            "metadata": metadata,
            "tuning_parameters": tuning_parameters,
            "search_space": search_space,
            "search_space_size": search_space_size,
            "compiler_report": compiler_report,
            "perf_stat": perf_stat,
            "baseline_runtime": baseline_runtime,
            "evaluation_history": [],
            "trend_analysis": {},
            "hard_guardrail_decision": {},
            "soft_guardrail_decision": {},
            "controlled_escape": {
                "status": "not_started",
                "attempts": [],
                "expansions": 0,
            },
            "iteration": 0,
            "max_iterations": resolve_max_tuning_iterations(
                kernel_config,
                getattr(args, "max_tuning_iterations", None),
            ),
            "evaluation_budget": max(
                int(getattr(args, "evaluation_budget", 50)), 1
            ),
            "trend_window": max(int(getattr(args, "trend_window", 10)), 3),
            "controlled_escape_enabled": escape_enabled,
            "stagnation_window": max(
                int(
                    getattr(args, "stagnation_window", None)
                    or metadata.get("stagnation_window", 10)
                ),
                2,
            ),
            "escape_improvement_threshold": max(
                float(
                    getattr(args, "escape_improvement_threshold", None)
                    if getattr(args, "escape_improvement_threshold", None)
                    is not None
                    else metadata.get("escape_improvement_threshold", 0.01)
                ),
                0.0,
            ),
            "max_escape_attempts": max(
                int(
                    getattr(args, "max_escape_attempts", None)
                    or metadata.get("max_escape_attempts", 10)
                ),
                1,
            ),
            "max_expansion_steps": max(
                int(
                    getattr(args, "max_expansion_steps", None)
                    or metadata.get("max_expansion_steps", 10)
                ),
                1,
            ),
            "evaluation_csv_path": evaluation_csv_path,
            "evaluation_db_path": evaluation_db_path,
            "tuning_context": tuning_context,
            "reservation_timeout_seconds": max(
                float(getattr(args, "reservation_timeout_seconds", 3600)),
                1.0,
            ),
        }
    finally:
        elapsed_seconds = perf_counter() - start_time
        logger.info(
            "event=initialization_timer elapsed_seconds=%.6f",
            elapsed_seconds,
        )


def code_site_extraction_node(state: GraphState) -> GraphState:
    """Extract code regions affected by each configured tuning parameter."""
    start_time = perf_counter()
    try:
        code_sites = extract_code_sites(state["app_config"])
        parameter_summary = {
            parameter_name: {
                "method": parameter_data["extraction_method"],
                "site_count": len(parameter_data["sites"]),
                "total_lines": parameter_data["total_lines"],
            }
            for parameter_name, parameter_data in code_sites.items()
            if not parameter_name.startswith("_")
        }
        logger.info(
            "event=code_sites_extracted parameters=%s",
            parameter_summary,
        )
        return {
            "message": "Code-site extraction completed",
            "code_sites": code_sites,
        }
    finally:
        logger.info(
            "event=code_site_extraction_timer elapsed_seconds=%.6f",
            perf_counter() - start_time,
        )


def analysis(state: GraphState) -> GraphState:
    """Run per-parameter analysis and return its state update."""
    result = analyze_parameters(
        code_sites=state["code_sites"],
        app_config=state["app_config"],
        hardware=state["hardware"],
        compiler_report=state["compiler_report"],
        perf_stat=state["perf_stat"],
        model=getattr(args, "tuning_llm", None),
        api_base=getattr(args, "analysis_api_base", None),
        max_workers=getattr(args, "analysis_max_workers", None) or 8,
    )
    logger.info(
        "event=analysis_generated parameters=%s failed_parameters=%s",
        sorted(name for name in result if not name.startswith("_")),
        result.get("_metadata", {}).get("failed_parameters", []),
    )
    return {"analysis": result}


def synthesis(state: GraphState) -> GraphState:
    """Synthesize cross-parameter results from ``state['analysis']``."""
    analysis_result = state["analysis"]
    parameter_names = [
        name for name in analysis_result if not name.startswith("_")
    ]
    try:
        result = synthesize_parameters(
            per_parameter_analysis=analysis_result,
            app_config=state["app_config"],
            hardware=state["hardware"],
            compiler_report=state["compiler_report"],
            perf_stat=state["perf_stat"],
            model=getattr(args, "tuning_llm", None),
            api_base=getattr(args, "analysis_api_base", None),
        )
    except SynthesisError as error:
        logger.error("event=synthesis_failed error=%s", error)
        result = placeholder_synthesis(
            parameter_names,
            error=str(error),
            model=getattr(args, "tuning_llm", None),
            total_tokens=error.total_tokens,
            attempts=error.attempts,
        )
    logger.info(
        "event=synthesis_generated status=%s interactions=%d "
        "missing_constraints=%d",
        result.get("_metadata", {}).get("status", "unknown"),
        len(result.get("parameter_interactions", {}).get("pairs", [])),
        len(result.get("missing_constraints", [])),
    )
    return {"synthesis": result}


def analysis_and_synthesis_node(state: GraphState) -> GraphState:
    """Run separate analysis and synthesis functions in one graph node."""
    start_time = perf_counter()
    try:
        analysis_update = analysis(state)
        state_after_analysis = {**state, **analysis_update}
        synthesis_update = synthesis(state_after_analysis)
        return {
            "message": "Analysis and synthesis completed",
            **analysis_update,
            **synthesis_update,
        }
    finally:
        logger.info(
            "event=analysis_and_synthesis_timer elapsed_seconds=%.6f",
            perf_counter() - start_time,
        )


def guardrail(state: GraphState) -> GraphState:
    """Classify constraints and create hard/soft guardrails through tools."""
    start_time = perf_counter()
    try:
        guardrails = generate_guardrails(
            app_config=state["app_config"],
            hardware=state["hardware"],
            analysis=state["analysis"],
            synthesis=state["synthesis"],
            compiler_report=state["compiler_report"],
            perf_stat=state["perf_stat"],
            model=getattr(args, "tuning_llm", None),
            api_base=getattr(args, "analysis_api_base", None),
        )
        logger.info(
            "event=guardrails_generated hard_count=%d soft_count=%d phase=%s",
            len(guardrails["hard_guardrails"]),
            len(guardrails["soft_guardrails"]),
            guardrails["metadata"]["phase"],
        )
        return {
            "message": "Guardrail generation completed",
            "guardrails": guardrails,
        }
    finally:
        logger.info(
            "event=guardrail_timer elapsed_seconds=%.6f",
            perf_counter() - start_time,
        )


def _execute_configurations(
    state: GraphState,
    configurations: list[dict[str, Any]],
    *,
    phase: str,
    iteration: int,
) -> list[dict[str, Any]]:
    """Execute, annotate, and persist one generated configuration batch."""
    baseline_runtime = state["baseline_runtime"]
    execution_config = state["app_config"]["kernel"].get("execution", {})
    compiler = getattr(args, "compiler", None) or execution_config.get(
        "compiler", "gcc"
    )
    compiler = shutil.which(compiler) or compiler
    online_tuning = getattr(args, "tuning_type", "online") == "online"
    results_table = results_table_for(state["app_config"])
    store, tuning_context = _evaluation_store_for_state(
        state, compiler=compiler
    )
    schema = state["search_space"]
    stale_after_seconds = float(
        state.get("reservation_timeout_seconds", 3600)
    )

    for configuration in configurations:
        try:
            configuration["runtime_seconds"] = None
            configuration["speedup"] = None
            configuration["error_message"] = None
            if not online_tuning:
                configuration["status"] = "not_executed"
                configuration["error_message"] = (
                    "Live configuration execution is disabled in offline mode"
                )
                continue
            if results_table is None and (
                baseline_runtime is None or baseline_runtime <= 0
            ):
                configuration["status"] = "baseline_unavailable"
                configuration["error_message"] = (
                    "A positive default runtime is required to calculate speedup"
                )
                continue

            reservation = store.reserve(
                configuration["parameters"],
                tuning_context,
                schema=schema,
                owner=f"{os.getpid()}:{uuid.uuid4()}",
                stale_after_seconds=stale_after_seconds,
            )
            configuration["config_hash"] = reservation.config_hash
            if not reservation.acquired:
                _apply_previous_evaluation(configuration, reservation)
                continue

            if results_table is not None:
                outcome = results_table.lookup(configuration["parameters"])
                configuration.update(outcome)
                payload = _evaluation_result_payload(
                    configuration, phase=phase, iteration=iteration
                )
                if outcome["status"] == "success":
                    logger.info(
                        "event=configuration_looked_up config_id=%s phase=%s "
                        "speedup=%.6f",
                        configuration.get("config_id", "unknown"),
                        phase,
                        outcome["speedup"],
                    )
                    store.mark_evaluated(
                        reservation.config_hash, payload, owner=str(reservation.owner)
                    )
                else:
                    logger.warning(
                        "event=configuration_execution_failed config_id=%s "
                        "phase=%s error=%s",
                        configuration.get("config_id", "unknown"),
                        phase,
                        outcome["error_message"],
                    )
                    store.mark_failed(
                        reservation.config_hash,
                        error_message=str(outcome["error_message"]),
                        result=payload,
                        owner=str(reservation.owner),
                    )
                continue

            try:
                runtime = collect_configuration_runtime(
                    app_config=state["app_config"],
                    parameters=configuration["parameters"],
                    compiler=compiler,
                )
            except (KeyError, TypeError, ValueError) as error:
                configuration["status"] = "execution_failed"
                configuration["error_message"] = str(error)
                logger.warning(
                    "event=configuration_execution_failed config_id=%s phase=%s error=%s",
                    configuration.get("config_id", "unknown"),
                    phase,
                    error,
                )
                store.mark_failed(
                    reservation.config_hash,
                    error_message=str(error),
                    result=_evaluation_result_payload(
                        configuration, phase=phase, iteration=iteration
                    ),
                    owner=str(reservation.owner),
                )
                continue

            if runtime is None or runtime <= 0:
                configuration["status"] = "execution_failed"
                configuration["error_message"] = (
                    "Configuration compilation or execution failed"
                )
                logger.warning(
                    "event=configuration_execution_failed config_id=%s phase=%s",
                    configuration.get("config_id", "unknown"),
                    phase,
                )
                store.mark_failed(
                    reservation.config_hash,
                    error_message=str(configuration["error_message"]),
                    result=_evaluation_result_payload(
                        configuration, phase=phase, iteration=iteration
                    ),
                    owner=str(reservation.owner),
                )
                continue

            configuration["status"] = "success"
            configuration["runtime_seconds"] = runtime
            configuration["speedup"] = baseline_runtime / runtime
            logger.info(
                "event=configuration_executed config_id=%s phase=%s "
                "runtime_seconds=%.6f speedup=%.6f",
                configuration.get("config_id", "unknown"),
                phase,
                runtime,
                configuration["speedup"],
            )
            store.mark_evaluated(
                reservation.config_hash,
                _evaluation_result_payload(
                    configuration, phase=phase, iteration=iteration
                ),
                owner=str(reservation.owner),
            )
        finally:
            _stamp_wallclock(configuration)

    evaluation_csv_path = state.get("evaluation_csv_path", "")
    if evaluation_csv_path:
        save_tuning_configurations(
            csv_path=evaluation_csv_path,
            configurations=configurations,
            parameter_names=list(state["search_space"].keys()),
            iteration=iteration,
            phase=phase,
        )
    # Timing is recorded in the CSV only; keep it out of evaluation history so
    # it does not reach LLM prompts.
    for configuration in configurations:
        for key in ("wallclock_seconds", "timestamp", "node_seconds"):
            configuration.pop(key, None)
    return configurations


def _evaluation_store_for_state(
    state: GraphState,
    *,
    compiler: str,
) -> tuple[EvaluationStore, dict[str, Any]]:
    """Resolve the store/context, including a backward-compatible test path."""
    db_path = state.get("evaluation_db_path")
    if not db_path:
        csv_path = state.get("evaluation_csv_path")
        db_path = (
            str(Path(csv_path).with_suffix(".db"))
            if csv_path
            else str(Path("results") / "evaluations.db")
        )
    context = state.get("tuning_context")
    if not context:
        context = build_tuning_context(
            state["app_config"],
            state.get("hardware", {}),
            compiler=compiler,
            source_code=state.get("source_code", {}),
        )
    return EvaluationStore(db_path), context


def _evaluation_result_payload(
    configuration: dict[str, Any],
    *,
    phase: str,
    iteration: int,
) -> dict[str, Any]:
    return {
        "config_id": configuration.get("config_id"),
        "phase": phase,
        "iteration": iteration,
        "status": configuration.get("status"),
        "runtime_seconds": configuration.get("runtime_seconds"),
        "speedup": configuration.get("speedup"),
        "error_message": configuration.get("error_message"),
    }


def _apply_previous_evaluation(
    configuration: dict[str, Any],
    reservation: Reservation,
) -> None:
    """Return historical state without allowing the benchmark to run."""
    previous = reservation.previous_result or {}
    configuration["previous_result"] = previous or None
    configuration["runtime_seconds"] = previous.get("runtime_seconds")
    configuration["speedup"] = previous.get("speedup")
    if reservation.status == "evaluated":
        configuration["status"] = "already_evaluated"
        configuration["error_message"] = None
    elif reservation.status == "failed":
        configuration["status"] = "already_failed"
        configuration["error_message"] = (
            reservation.error_message
            or previous.get("error_message")
            or "Previous evaluation failed"
        )
    else:
        configuration["status"] = "already_reserved"
        configuration["error_message"] = (
            "Configuration is currently reserved by another worker"
        )
    logger.info(
        "event=dedup_evaluation_skipped config_id=%s config_hash=%s status=%s",
        configuration.get("config_id", "unknown"),
        reservation.config_hash[:12],
        reservation.status,
    )


def tuning(state: GraphState) -> GraphState:
    """Generate and execute one cold-start or informed tuning batch."""
    start_time = perf_counter()
    try:
        evaluation_history = state.get("evaluation_history", [])
        iteration = state.get("iteration", 0)
        evaluation_budget = state.get("evaluation_budget", 50)
        remaining_budget = max(
            evaluation_budget - len(evaluation_history),
            0,
        )
        execution_config = state["app_config"]["kernel"].get("execution", {})
        compiler = getattr(args, "compiler", None) or execution_config.get(
            "compiler", "gcc"
        )
        store, tuning_context = _evaluation_store_for_state(
            state, compiler=shutil.which(compiler) or compiler
        )
        validation_tool = CandidateValidationTool(
            store,
            tuning_context=tuning_context,
            schema=state["search_space"],
        )
        batch_size = min(
            getattr(args, "cold_start_batch_size", 10),
            remaining_budget,
        )
        agent = TuningAgent(
            batch_size=batch_size,
            model=getattr(args, "tuning_llm", None),
            api_base=getattr(args, "analysis_api_base", None),
            candidate_validator=validation_tool.validate_candidates,
            prior_evaluation_count=validation_tool.evaluated_count(),
        )
        tuning_result = agent.run(
            app_config=state["app_config"],
            hardware=state["hardware"],
            analysis=state["analysis"],
            synthesis=state["synthesis"],
            guardrails=state["guardrails"],
            compiler_report=state["compiler_report"],
            perf_stat=state["perf_stat"],
            baseline_runtime=state["baseline_runtime"],
            code_sites=state["code_sites"],
            source_code=state["source_code"],
            search_space_size=state["search_space_size"],
            iteration=iteration,
            evaluation_history=evaluation_history,
            trend_analysis=state.get("trend_analysis", {}),
        )
        logger.info(
            "event=configurations_generated phase=%s iteration=%d count=%d status=%s",
            tuning_result["phase"],
            iteration,
            len(tuning_result["configurations"]),
            tuning_result["metadata"]["status"],
        )

        executed = _execute_configurations(
            state,
            tuning_result["configurations"],
            phase=tuning_result["phase"],
            iteration=iteration,
        )
        successful_executions = sum(
            configuration.get("status") == "success" for configuration in executed
        )
        online_tuning = getattr(args, "tuning_type", "online") == "online"
        tuning_result["metadata"]["execution"] = {
            "attempted": (
                len(tuning_result["configurations"]) if online_tuning else 0
            ),
            "successful": successful_executions,
            "failed": (
                len(tuning_result["configurations"]) - successful_executions
                if online_tuning
                else 0
            ),
        }
        updated_history = [
            *evaluation_history,
            *({**configuration, "iteration": iteration} for configuration in executed),
        ]
        return {
            "message": (
                f"Tuning iteration {iteration} generation and execution "
                "completed"
            ),
            "tuning": tuning_result,
            "evaluation_history": updated_history,
        }
    finally:
        logger.info(
            "event=tuning_timer elapsed_seconds=%.6f",
            perf_counter() - start_time,
        )


def _latest_batch_execution_failures(
    state: GraphState,
) -> list[dict[str, Any]]:
    """Return execution failures from the latest tuning-node output only."""
    iteration = state["iteration"]
    return [
        {**configuration, "iteration": iteration}
        for configuration in state.get("tuning", {}).get("configurations", [])
        if configuration.get("status") == "execution_failed"
    ]


def route_after_tuning(state: GraphState) -> str:
    """Route failed batches through hard guardrails before retrying tuning."""
    return "execution_failure" if _latest_batch_execution_failures(state) else "evaluated"


def hard_guardrail_update(state: GraphState) -> GraphState:
    """Ask the guardrail agent about failures from the just-executed batch."""
    start_time = perf_counter()
    try:
        iteration = state["iteration"]
        failures = _latest_batch_execution_failures(state)
        if not failures:
            decision = {
                "status": "no_failures",
                "iteration": iteration,
                "failed_evaluations": 0,
                "added_guardrail_ids": [],
            }
            logger.info(
                "event=hard_guardrail_failure_update_skipped iteration=%d "
                "reason=no_failures",
                iteration,
            )
            return {
                "message": "No execution failures required hard-guardrail review",
                "hard_guardrail_decision": decision,
            }

        guardrails = update_hard_guardrails_from_failures(
            current_guardrails=state["guardrails"],
            failed_evaluations=failures,
            parameter_space=state["search_space"],
            iteration=iteration,
            model=getattr(args, "tuning_llm", None),
            api_base=getattr(args, "analysis_api_base", None),
        )
        decision = guardrails.get("metadata", {}).get("failure_update", {})
        logger.info(
            "event=hard_guardrails_updated_from_failures iteration=%d failures=%d "
            "added=%s status=%s",
            iteration,
            len(failures),
            decision.get("added_guardrail_ids", []),
            decision.get("status", "unknown"),
        )
        return {
            "message": "Execution-failure hard-guardrail review completed",
            "guardrails": guardrails,
            "hard_guardrail_decision": decision,
        }
    finally:
        logger.info(
            "event=hard_guardrail_update_timer elapsed_seconds=%.6f",
            perf_counter() - start_time,
        )


def route_after_hard_guardrail_update(state: GraphState) -> str:
    """Retry tuning unless the failed batch consumed the evaluation budget."""
    if len(state["evaluation_history"]) >= state["evaluation_budget"]:
        return "budget_exhausted"
    return "retry"


def trend_analysis(state: GraphState) -> GraphState:
    """Analyze the just-evaluated batch without completing the iteration yet."""
    start_time = perf_counter()
    try:
        kernel = state["app_config"]["kernel"]
        recent_history = state["evaluation_history"][-state["trend_window"] :]
        tuning_agent = TuningAgent(
            model=getattr(args, "tuning_llm", None),
            api_base=getattr(args, "analysis_api_base", None),
        )
        result = tuning_agent.analyze_trends(
            evaluation_history=recent_history,
            parameter_space=state["search_space"],
            kernel_name=str(kernel.get("name") or "unknown"),
            iteration=state["iteration"],
        )
        logger.info(
            "event=trend_analysis_generated iteration=%d evaluations=%d status=%s",
            state["iteration"],
            result["n_evaluations_analyzed"],
            result["metadata"]["status"],
        )
        return {
            "message": f"Trend analysis completed for iteration {state['iteration']}",
            "trend_analysis": result,
        }
    finally:
        logger.info(
            "event=trend_analysis_timer elapsed_seconds=%.6f",
            perf_counter() - start_time,
        )


def soft_guardrail_update(state: GraphState) -> GraphState:
    """Apply trend-based soft guardrails, then mark this iteration complete."""
    start_time = perf_counter()
    completed_iteration = state["iteration"] + 1
    try:
        guardrails = update_soft_guardrails_from_trends(
            current_guardrails=state["guardrails"],
            trend_analysis=state["trend_analysis"],
            evaluation_history=state["evaluation_history"],
            parameter_space=state["search_space"],
            iteration=completed_iteration,
            model=getattr(args, "tuning_llm", None),
            api_base=getattr(args, "analysis_api_base", None),
        )
        decision = guardrails.get("metadata", {}).get("trend_update", {})
        logger.info(
            "event=tuning_iteration_completed iteration=%d "
            "soft_guardrails=%d updated=%s status=%s",
            completed_iteration,
            len(guardrails.get("soft_guardrails", [])),
            decision.get("updated_guardrail_ids", []),
            decision.get("status", "unknown"),
        )
        return {
            "message": (
                f"Tuning iteration {completed_iteration} completed after trend "
                "analysis and soft-guardrail update"
            ),
            "guardrails": guardrails,
            "soft_guardrail_decision": decision,
            "iteration": completed_iteration,
        }
    finally:
        logger.info(
            "event=soft_guardrail_update_timer elapsed_seconds=%.6f",
            perf_counter() - start_time,
        )


def _best_successful_evaluation(
    history: list[dict[str, Any]],
) -> tuple[dict[str, Any], float]:
    candidates = [record for record in history if finite_speedup(record) is not None]
    if not candidates:
        return {}, 0.0
    best = max(candidates, key=lambda record: finite_speedup(record) or float("-inf"))
    return dict(best.get("parameters") or {}), float(finite_speedup(best) or 0.0)


def controlled_escape(state: GraphState) -> GraphState:
    """Run bounded single-proposal escape attempts and expansion/contraction."""
    start_time = perf_counter()
    history = list(state.get("evaluation_history", []))
    guardrails = state["guardrails"]
    threshold = float(state["escape_improvement_threshold"])
    max_attempts = int(state["max_escape_attempts"])
    max_expansions = int(state["max_expansion_steps"])
    assessment = stagnation_assessment(
        history, state["stagnation_window"], threshold
    )
    result: dict[str, Any] = {
        "status": "running",
        "stagnation": assessment,
        "attempts": [],
        "failed_directions": [],
        "expansions": 0,
        "contraction_guardrail_ids": [],
    }
    execution_config = state["app_config"]["kernel"].get("execution", {})
    compiler = getattr(args, "compiler", None) or execution_config.get(
        "compiler", "gcc"
    )
    escape_store, escape_context = _evaluation_store_for_state(
        state, compiler=shutil.which(compiler) or compiler
    )
    escape_validation_tool = CandidateValidationTool(
        escape_store,
        tuning_context=escape_context,
        schema=state["search_space"],
    )
    agent = ControlledEscapeAgent(
        model=getattr(args, "tuning_llm", None),
        api_base=getattr(args, "analysis_api_base", None),
        candidate_validator=escape_validation_tool.validate_candidates,
    )
    best_config, best_speedup = _best_successful_evaluation(history)

    try:
        for attempt in range(1, max_attempts + 1):
            if len(history) >= state["evaluation_budget"]:
                result["status"] = "budget_exhausted"
                break
            try:
                proposal = agent.propose(
                    app_config=state["app_config"],
                    hardware=state["hardware"],
                    synthesis=state["synthesis"],
                    trend_analysis=state.get("trend_analysis", {}),
                    guardrails=guardrails,
                    evaluation_history=history[-state["trend_window"] :],
                    best_config=best_config,
                    best_speedup=best_speedup,
                    iteration=state["iteration"],
                    attempt_number=attempt,
                    max_attempts=max_attempts,
                    failed_directions=result["failed_directions"],
                )
            except EscapeDirectionsExhausted as error:
                logger.info(
                    "event=controlled_escape_directions_exhausted attempt=%d "
                    "failed_directions=%s",
                    attempt,
                    result["failed_directions"],
                )
                result["attempts"].append(
                    {"attempt": attempt, "status": "directions_exhausted", "error": str(error)}
                )
                result["status"] = "directions_exhausted"
                break
            except Exception as error:
                logger.warning(
                    "event=controlled_escape_proposal_failed attempt=%d error=%s",
                    attempt,
                    error,
                )
                result["attempts"].append(
                    {"attempt": attempt, "status": "generation_failed", "error": str(error)}
                )
                continue

            executed = _execute_configurations(
                state,
                [proposal],
                phase="controlled_escape",
                iteration=state["iteration"],
            )[0]
            executed_record = {**executed, "iteration": state["iteration"]}
            history.append(executed_record)
            direction_key = str(proposal["direction_key"])
            measured = finite_speedup(executed)
            if measured is None:
                result["failed_directions"].append(direction_key)
                result["attempts"].append(
                    {
                        "attempt": attempt,
                        "status": "execution_failed",
                        "direction": direction_key,
                        "config_id": proposal["config_id"],
                    }
                )
                if executed.get("status") == "execution_failed":
                    guardrails = update_hard_guardrails_from_failures(
                        current_guardrails=guardrails,
                        failed_evaluations=[executed_record],
                        parameter_space=state["search_space"],
                        iteration=state["iteration"],
                        model=getattr(args, "tuning_llm", None),
                        api_base=getattr(args, "analysis_api_base", None),
                    )
                continue

            gain = measured - best_speedup
            if gain <= threshold:
                result["failed_directions"].append(direction_key)
                result["attempts"].append(
                    {
                        "attempt": attempt,
                        "status": "no_improvement",
                        "direction": direction_key,
                        "config_id": proposal["config_id"],
                        "speedup": measured,
                        "gain": gain,
                    }
                )
                continue

            result["attempts"].append(
                {
                    "attempt": attempt,
                    "status": "improved",
                    "direction": direction_key,
                    "config_id": proposal["config_id"],
                    "speedup": measured,
                    "gain": gain,
                }
            )
            best_config = dict(proposal["parameters"])
            best_speedup = measured
            current_proposal = proposal
            current_gain = gain

            for expansion_step in range(1, max_expansions + 1):
                guardrails = expand_soft_guardrails_from_escape(
                    current_guardrails=guardrails,
                    escaped_configuration=current_proposal["parameters"],
                    boundary_crossed=current_proposal["boundary_crossed"],
                    parameter_space=state["search_space"],
                    speedup_gain=current_gain,
                    iteration=state["iteration"],
                )
                if guardrails.get("metadata", {}).get("escape_expansion", {}).get(
                    "status"
                ) == "expanded":
                    result["expansions"] += 1
                if len(history) >= state["evaluation_budget"]:
                    break
                sequence = max_attempts + expansion_step
                try:
                    follow_up = agent.propose(
                        app_config=state["app_config"],
                        hardware=state["hardware"],
                        synthesis=state["synthesis"],
                        trend_analysis=state.get("trend_analysis", {}),
                        guardrails=guardrails,
                        evaluation_history=history[-state["trend_window"] :],
                        best_config=best_config,
                        best_speedup=best_speedup,
                        iteration=state["iteration"],
                        attempt_number=sequence,
                        max_attempts=max_attempts + max_expansions,
                        failed_directions=result["failed_directions"],
                        continuation_direction=current_proposal["boundary_crossed"],
                    )
                except Exception as error:
                    result["attempts"].append(
                        {
                            "attempt": sequence,
                            "status": "continuation_generation_failed",
                            "error": str(error),
                        }
                    )
                    break
                follow_result = _execute_configurations(
                    state,
                    [follow_up],
                    phase="controlled_escape_expansion",
                    iteration=state["iteration"],
                )[0]
                history.append(
                    {**follow_result, "iteration": state["iteration"]}
                )
                follow_speedup = finite_speedup(follow_result)
                follow_gain = (
                    follow_speedup - best_speedup
                    if follow_speedup is not None
                    else float("-inf")
                )
                result["attempts"].append(
                    {
                        "attempt": sequence,
                        "status": (
                            "expansion_improved"
                            if follow_gain > threshold
                            else "expansion_plateau"
                        ),
                        "direction": follow_up["direction_key"],
                        "config_id": follow_up["config_id"],
                        "speedup": follow_speedup,
                        "gain": follow_gain if math.isfinite(follow_gain) else None,
                    }
                )
                if follow_gain <= threshold:
                    break
                current_proposal = follow_up
                current_gain = follow_gain
                best_config = dict(follow_up["parameters"])
                best_speedup = float(follow_speedup)

            trend_agent = TuningAgent(
                model=getattr(args, "tuning_llm", None),
                api_base=getattr(args, "analysis_api_base", None),
            )
            trend_result = trend_agent.analyze_trends(
                evaluation_history=history[-state["trend_window"] :],
                parameter_space=state["search_space"],
                kernel_name=str(state["app_config"]["kernel"].get("name") or "unknown"),
                iteration=state["iteration"],
            )
            result["status"] = "improved"
            result["best_speedup"] = best_speedup
            result["elapsed_seconds"] = perf_counter() - start_time
            logger.info(
                "event=controlled_escape_succeeded attempts=%d expansions=%d best_speedup=%.6f",
                len(result["attempts"]),
                result["expansions"],
                best_speedup,
            )
            return {
                "message": "Controlled escape improved the best configuration",
                "evaluation_history": history,
                "guardrails": guardrails,
                "trend_analysis": trend_result,
                "controlled_escape": result,
            }
        else:
            result["status"] = "attempts_exhausted"

        # Every escape failed either way: contract around the measured best.
        if result["status"] in {"attempts_exhausted", "directions_exhausted"}:
            contracted = contract_soft_guardrails_after_failed_escape(
                current_guardrails=guardrails,
                evaluation_history=history,
                parameter_space=state["search_space"],
                iteration=state["iteration"],
                degradation_epsilon=threshold,
            )
            contraction = contracted.get("metadata", {}).get(
                "escape_contraction", {}
            )
            result["contraction_guardrail_ids"] = contraction.get(
                "updated_guardrail_ids", []
            )
            guardrails = contracted
            result["status"] = (
                "contracted" if result["contraction_guardrail_ids"] else "terminated"
            )
        result["elapsed_seconds"] = perf_counter() - start_time
        logger.info(
            "event=controlled_escape_completed status=%s attempts=%d contractions=%s",
            result["status"],
            len(result["attempts"]),
            result["contraction_guardrail_ids"],
        )
        return {
            "message": f"Controlled escape completed with status {result['status']}",
            "evaluation_history": history,
            "guardrails": guardrails,
            "controlled_escape": result,
        }
    finally:
        logger.info(
            "event=controlled_escape_timer elapsed_seconds=%.6f",
            perf_counter() - start_time,
        )


def route_after_soft_guardrail_update(state: GraphState) -> str:
    """Continue the feedback cycle after a fully completed iteration."""
    if getattr(args, "tuning_type", "offline") != "online":
        return "stop"
    if state["iteration"] >= state["max_iterations"]:
        return "stop"
    if len(state["evaluation_history"]) >= state["evaluation_budget"]:
        return "stop"
    if not state.get("tuning", {}).get("configurations"):
        generation_status = (
            state.get("tuning", {}).get("metadata", {}).get("status")
        )
        if generation_status != "skipped_after_retries":
            return "stop"
    if (
        state.get("controlled_escape_enabled", True)
        and has_enforceable_soft_guardrail(state.get("guardrails", {}))
    ):
        assessment = stagnation_assessment(
            state.get("evaluation_history", []),
            state.get("stagnation_window", 10),
            state.get("escape_improvement_threshold", 0.01),
        )
        if assessment["stagnant"]:
            logger.info(
                "event=stagnation_detected window=%d improvement=%.6f epsilon=%.6f",
                assessment["window"],
                assessment["window_improvement"],
                assessment["epsilon"],
            )
            return "escape"
    return "continue"


def route_after_controlled_escape(state: GraphState) -> str:
    """Resume normal search after success/contraction or stop at a terminal state."""
    if len(state.get("evaluation_history", [])) >= state.get("evaluation_budget", 50):
        return "stop"
    status = state.get("controlled_escape", {}).get("status")
    return "continue" if status in {"improved", "contracted"} else "stop"


def route_after_trend_analysis(state: GraphState) -> str:
    """Backward-compatible alias for the post-iteration router."""
    return route_after_soft_guardrail_update(state)


def orchestrator(state: GraphState) -> GraphState:
    start_time = perf_counter()
    try:
        logger.info(
            "event=orchestrator_initialized source_code_keys=%s hardware_keys=%s",
            sorted(state["source_code"]),
            sorted(state["hardware"].keys()),
        )
        return {"message": "Inside Orchestrator node"}
    finally:
        elapsed_seconds = perf_counter() - start_time
        logger.info(
            "event=orchestrator_timer elapsed_seconds=%.6f",
            elapsed_seconds,
        )


def end_node(state: GraphState) -> GraphState:
    # logger.info(
    #     "event=tuning_completed configuration_keys=%s",
    #     state,
    # )
    print("Tuning completed. Final state:")
    print(state)
    return state


def logged_node(
    node_name: str,
    node: Callable[[GraphState], dict[str, Any]],
    timing_recorder: TimingRecorder | None = None,
) -> Callable[[GraphState], dict[str, Any]]:
    """Wrap a node so every execution outcome is logged."""

    @wraps(node)
    def wrapper(state: GraphState) -> dict[str, Any]:
        logger.info("event=node_started node=%s", node_name)
        if timing_recorder is not None:
            timing_recorder.start_node(node_name)
        started = perf_counter()
        try:
            result = node(state)
        except Exception as error:
            elapsed_seconds = perf_counter() - started
            if timing_recorder is not None:
                timing_recorder.record_node(
                    node=node_name,
                    elapsed_seconds=elapsed_seconds,
                    status="failed",
                    iteration=state.get("iteration"),
                    error=str(error),
                )
            logger.exception(
                "event=node_failed node=%s elapsed_seconds=%.6f",
                node_name,
                elapsed_seconds,
            )
            raise

        elapsed_seconds = perf_counter() - started
        if timing_recorder is not None:
            timing_recorder.record_node(
                node=node_name,
                elapsed_seconds=elapsed_seconds,
                status="completed",
                iteration=state.get("iteration"),
            )
        logger.info(
            "event=node_completed node=%s elapsed_seconds=%.6f result_keys=%s",
            node_name,
            elapsed_seconds,
            sorted(result.keys()),
        )
        return result

    return wrapper


def build_graph(timing_recorder: TimingRecorder | None = None):
    builder = StateGraph(GraphState)

    def timed(node_name: str, node: Callable):
        return logged_node(node_name, node, timing_recorder)

    builder.add_node("start", timed("start", start_node))
    builder.add_node(
        "initialization",
        timed("initialization", initialization_node),
    )
    builder.add_node(
        "code_site_extraction",
        timed("code_site_extraction", code_site_extraction_node),
    )
    builder.add_node(
        "analysis_and_synthesis",
        timed("analysis_and_synthesis", analysis_and_synthesis_node),
    )
    builder.add_node(
        "guardrail",
        timed("guardrail", guardrail),
    )
    builder.add_node(
        "tuning",
        timed("tuning", tuning),
    )
    builder.add_node(
        "trend_analysis",
        timed("trend_analysis", trend_analysis),
    )
    builder.add_node(
        "hard_guardrail_update",
        timed("hard_guardrail_update", hard_guardrail_update),
    )
    builder.add_node(
        "soft_guardrail_update",
        timed("soft_guardrail_update", soft_guardrail_update),
    )
    builder.add_node(
        "controlled_escape",
        timed("controlled_escape", controlled_escape),
    )
    builder.add_node(
        "orchestrator",
        timed("orchestrator", orchestrator),
    )
    builder.add_node("end", timed("end", end_node))

    builder.add_edge(START, "start")
    builder.add_edge("start", "initialization")
    builder.add_edge("initialization", "code_site_extraction")
    builder.add_edge("code_site_extraction", "analysis_and_synthesis")
    builder.add_edge("analysis_and_synthesis", "guardrail")
    builder.add_edge("guardrail", "tuning")
    builder.add_conditional_edges(
        "tuning",
        route_after_tuning,
        {
            "execution_failure": "hard_guardrail_update",
            "evaluated": "trend_analysis",
        },
    )
    builder.add_conditional_edges(
        "hard_guardrail_update",
        route_after_hard_guardrail_update,
        {
            "retry": "tuning",
            "budget_exhausted": "trend_analysis",
        },
    )
    builder.add_edge("trend_analysis", "soft_guardrail_update")
    builder.add_conditional_edges(
        "soft_guardrail_update",
        route_after_soft_guardrail_update,
        {
            "continue": "tuning",
            "escape": "controlled_escape",
            "stop": "orchestrator",
        },
    )
    builder.add_conditional_edges(
        "controlled_escape",
        route_after_controlled_escape,
        {
            "continue": "tuning",
            "stop": "orchestrator",
        },
    )
    builder.add_edge("orchestrator", "end")
    builder.add_edge("end", END)

    return builder.compile()


def main():
    parser = argparse.ArgumentParser(description="LASeR: Language-based Agentic Tuning")
    parser.add_argument(
        "--app_config",
        type=str,
        required=True,
        help="Path to the application configuration YAML file",
    )
    parser.add_argument(
        "--log_file",
        type=str,
        default="logs/laser.log",
        help=(
            "Base path for timestamped framework log files "
            "(default: logs/laser.log)"
        ),
    )
    parser.add_argument(
        "--evaluation-csv",
        "--evaluation_csv",
        dest="evaluation_csv",
        type=str,
        default=None,
        help=(
            "CSV path for tuning configurations, runtimes, and speedups "
            "(default: a run-specific file beside the framework log)"
        ),
    )
    parser.add_argument(
        "--timing-json",
        "--timing_json",
        dest="timing_json",
        type=str,
        default=None,
        help=(
            "JSON path for overall and per-LangGraph-node timing "
            "(default: a run-specific file beside the framework log)"
        ),
    )
    parser.add_argument(
        "--evaluation-db",
        dest="evaluation_db",
        type=str,
        default=None,
        help=(
            "Persistent SQLite exact-membership store "
            "(default: results/evaluations.db)"
        ),
    )
    parser.add_argument(
        "--import-evaluation-csv",
        dest="import_evaluation_csv",
        action="append",
        default=[],
        help=(
            "Existing compatible evaluation CSV to import into the current "
            "tuning context; may be repeated"
        ),
    )
    parser.add_argument(
        "--reservation-timeout-seconds",
        dest="reservation_timeout_seconds",
        type=float,
        default=3600,
        help="Age after which a crashed worker's reservation may be recovered",
    )
    parser.add_argument(
        "--tuning_type",
        choices=("offline", "online"),
        default="offline",
        help=(
            "Use live hardware detection for online tuning or kernel.hardware "
            "from the application configuration for offline tuning "
            "(default: offline)"
        ),
    )
    parser.add_argument(
        "--compiler",
        type=str,
        default=None,
        help=("Path or name of the compiler executable to use (overrides app_config)"),
    )
    parser.add_argument(
        "--tuning_llm",
        dest="tuning_llm",
        type=str,
        default=None,
        help=(
            "LLM used for analysis, synthesis, guardrail decisions, and tuning "
            "(tuning-agent fallback: LASER_TUNING_MODEL, then "
            "LASER_ANALYSIS_MODEL; default: "
            "openrouter:openai/gpt-4o-mini)"
        ),
    )
    parser.add_argument(
        "--analysis-api-base",
        dest="analysis_api_base",
        type=str,
        default=None,
        help=(
            "Optional OpenRouter API base URL for analysis, synthesis, "
            "guardrails, and tuning"
        ),
    )
    parser.add_argument(
        "--analysis-max-workers",
        dest="analysis_max_workers",
        type=int,
        default=None,
        help="Maximum concurrent per-parameter LLM calls (default: 8)",
    )
    parser.add_argument(
        "--cold-start-batch-size",
        dest="cold_start_batch_size",
        type=int,
        default=10,
        help=(
            "Maximum configurations proposed per cold-start or informed batch "
            "(default: 10)"
        ),
    )
    parser.add_argument(
        "--max-tuning-iterations",
        "--tuning-iterations",
        dest="max_tuning_iterations",
        type=int,
        default=None,
        help=(
            "Number of complete tuning iterations, where iteration 1 is cold "
            "start followed by trend analysis and soft-guardrail update "
            "(default: kernel.tuning.iterations, otherwise 5)"
        ),
    )
    parser.add_argument(
        "--evaluation-budget",
        dest="evaluation_budget",
        type=int,
        default=50,
        help="Maximum configurations evaluated across all batches (default: 50)",
    )
    parser.add_argument(
        "--trend-window",
        dest="trend_window",
        type=int,
        default=10,
        help="Most recent evaluation records supplied to trend analysis (default: 10)",
    )
    parser.add_argument(
        "--stagnation-window",
        dest="stagnation_window",
        type=int,
        default=None,
        help=(
            "Successful regular evaluations used for controlled-escape "
            "stagnation detection (default: kernel.tuning.stagnation_window or 10)"
        ),
    )
    parser.add_argument(
        "--escape-improvement-threshold",
        dest="escape_improvement_threshold",
        type=float,
        default=None,
        help=(
            "Minimum absolute speedup improvement that avoids stagnation and "
            "continues expansion (default: 0.01)"
        ),
    )
    parser.add_argument(
        "--max-escape-attempts",
        dest="max_escape_attempts",
        type=int,
        default=None,
        help="Maximum single-configuration escape probes per stagnation event (default: 10)",
    )
    parser.add_argument(
        "--max-expansion-steps",
        dest="max_expansion_steps",
        type=int,
        default=None,
        help="Safety cap for same-direction expansion probes (default: 10)",
    )
    parser.add_argument(
        "--disable-controlled-escape",
        dest="disable_controlled_escape",
        action="store_true",
        help="Disable stagnation-triggered controlled escape",
    )
    global args
    args = parser.parse_args()
    configured_logger = configure_logger(args.log_file)
    file_handler = next(
        handler
        for handler in configured_logger.handlers
        if isinstance(handler, logging.FileHandler)
    )
    run_log_path = Path(file_handler.baseFilename)
    if args.evaluation_csv is None:
        args.evaluation_csv = str(
            run_log_path.with_name(f"{run_log_path.stem}_evaluations.csv")
        )
    if args.timing_json is None:
        args.timing_json = str(
            run_log_path.with_name(f"{run_log_path.stem}_timing.json")
        )
    if args.evaluation_db is None:
        args.evaluation_db = str(
            Path(__file__).resolve().parent.parent / "results" / "evaluations.db"
        )
    logger.info("event=evaluation_csv_configured csv_file=%s", args.evaluation_csv)
    logger.info("event=evaluation_db_configured db_file=%s", args.evaluation_db)
    logger.info("event=timing_json_configured timing_file=%s", args.timing_json)

    global _RUN_STARTED, _TIMING_RECORDER
    timing_recorder = TimingRecorder()
    _RUN_STARTED = timing_recorder._started
    _TIMING_RECORDER = timing_recorder
    logger.info(
        "event=framework_started app_config=%s tuning_type=%s",
        args.app_config,
        args.tuning_type,
    )
    graph = build_graph(timing_recorder)
    framework_status = "failed"
    try:
        graph.invoke({"message": ""})
        framework_status = "completed"
    except Exception:
        logger.exception("event=framework_failed")
        raise
    finally:
        timing_recorder.finish(framework_status)
        try:
            timing_recorder.save(args.timing_json)
            logger.info(
                "event=timing_saved timing_file=%s overall_elapsed_seconds=%.6f",
                args.timing_json,
                timing_recorder.overall_elapsed_seconds,
            )
        except Exception:
            logger.exception(
                "event=timing_save_failed timing_file=%s", args.timing_json
            )
    logger.info("event=framework_completed")


if __name__ == "__main__":
    main()
