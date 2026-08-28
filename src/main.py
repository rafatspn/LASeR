import argparse
import logging
import shutil
from collections.abc import Callable
from functools import wraps
from time import perf_counter
from typing import Any, TypedDict

from langgraph.graph import END, START, StateGraph

from analysis import analyze_parameters
from code_site_extraction import extract_code_sites
from guardrail_agent import generate_guardrails
from logging_utils import LOGGER_NAME, configure_logger
from synthesis import SynthesisError, placeholder_synthesis, synthesize_parameters
from tuning_agent import TuningAgent
from initialize import (
    collect_baseline_measurements,
    collect_configuration_runtime,
    generate_compiler_details,
    get_hardware_details,
    get_search_space_size,
    read_source_codes,
    read_yaml_file,
)


logger = logging.getLogger(LOGGER_NAME)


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
    baseline_runtime: float | None
    code_sites: dict[str, Any]
    analysis: dict[str, Any]
    synthesis: dict[str, Any]
    guardrails: dict[str, Any]
    tuning: dict[str, Any]
    evaluation_history: list[dict[str, Any]]
    trend_analysis: dict[str, Any]
    iteration: int
    max_iterations: int
    evaluation_budget: int
    trend_window: int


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
        compiler_report = generate_compiler_details(
            source_file=source_config["file"],
            compile_flags=compiler_flags,
            include_dirs=source_config.get("include_dirs", []),
            compiler=compiler_bin,
        )
        if args.tuning_type == "online":
            baseline_runtime, perf_stat = collect_baseline_measurements(
                source_file=source_config["file"],
                compile_flags=compiler_flags,
                include_dirs=source_config.get("include_dirs", []),
                run_args=execution_cfg.get("run_args", []),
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
        search_space = kernel_config["tuning_parameters"]
        search_space_size = get_search_space_size(search_space)
        tuning_parameters = list(search_space.keys())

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
            "iteration": 0,
            "max_iterations": max(
                int(getattr(args, "max_tuning_iterations", 5)), 1
            ),
            "evaluation_budget": max(
                int(getattr(args, "evaluation_budget", 50)), 1
            ),
            "trend_window": max(int(getattr(args, "trend_window", 10)), 3),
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
        agent = TuningAgent(
            batch_size=min(
                getattr(args, "cold_start_batch_size", 10),
                remaining_budget,
            ),
            model=getattr(args, "tuning_llm", None),
            api_base=getattr(args, "analysis_api_base", None),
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

        baseline_runtime = state["baseline_runtime"]
        execution_config = state["app_config"]["kernel"].get("execution", {})
        compiler = getattr(args, "compiler", None) or execution_config.get(
            "compiler",
            "gcc",
        )
        compiler = shutil.which(compiler) or compiler
        online_tuning = getattr(args, "tuning_type", "online") == "online"

        successful_executions = 0
        for configuration in tuning_result["configurations"]:
            configuration["runtime_seconds"] = None
            configuration["speedup"] = None
            configuration["error_message"] = None

            if not online_tuning:
                configuration["status"] = "not_executed"
                configuration["error_message"] = (
                    "Live configuration execution is disabled in offline mode"
                )
                continue
            if baseline_runtime is None or baseline_runtime <= 0:
                configuration["status"] = "baseline_unavailable"
                configuration["error_message"] = (
                    "A positive default runtime is required to calculate speedup"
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
                    "event=configuration_execution_failed config_id=%s error=%s",
                    configuration.get("config_id", "unknown"),
                    error,
                )
                continue

            if runtime is None or runtime <= 0:
                configuration["status"] = "execution_failed"
                configuration["error_message"] = (
                    "Configuration compilation or execution failed"
                )
                logger.warning(
                    "event=configuration_execution_failed config_id=%s",
                    configuration.get("config_id", "unknown"),
                )
                continue

            configuration["status"] = "success"
            configuration["runtime_seconds"] = runtime
            configuration["speedup"] = baseline_runtime / runtime
            successful_executions += 1
            logger.info(
                "event=configuration_executed config_id=%s "
                "runtime_seconds=%.6f speedup=%.6f",
                configuration.get("config_id", "unknown"),
                runtime,
                configuration["speedup"],
            )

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
            *(
                {
                    **configuration,
                    "iteration": iteration,
                }
                for configuration in tuning_result["configurations"]
            ),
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


def trend_analysis(state: GraphState) -> GraphState:
    """Run the trend tool and pass its verdict to the next tuning iteration."""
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
            "iteration": state["iteration"] + 1,
        }
    finally:
        logger.info(
            "event=trend_analysis_timer elapsed_seconds=%.6f",
            perf_counter() - start_time,
        )


def route_after_trend_analysis(state: GraphState) -> str:
    """Continue the feedback cycle while execution and budgets permit it."""
    if getattr(args, "tuning_type", "offline") != "online":
        return "stop"
    if state["iteration"] >= state["max_iterations"]:
        return "stop"
    if len(state["evaluation_history"]) >= state["evaluation_budget"]:
        return "stop"
    if not state.get("tuning", {}).get("configurations"):
        return "stop"
    return "continue"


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
) -> Callable[[GraphState], dict[str, Any]]:
    """Wrap a node so every execution outcome is logged."""

    @wraps(node)
    def wrapper(state: GraphState) -> dict[str, Any]:
        logger.info("event=node_started node=%s", node_name)
        try:
            result = node(state)
        except Exception:
            logger.exception("event=node_failed node=%s", node_name)
            raise

        logger.info(
            "event=node_completed node=%s result_keys=%s",
            node_name,
            sorted(result.keys()),
        )
        return result

    return wrapper


def build_graph():
    builder = StateGraph(GraphState)

    builder.add_node("start", logged_node("start", start_node))
    builder.add_node(
        "initialization",
        logged_node("initialization", initialization_node),
    )
    builder.add_node(
        "code_site_extraction",
        logged_node("code_site_extraction", code_site_extraction_node),
    )
    builder.add_node(
        "analysis_and_synthesis",
        logged_node("analysis_and_synthesis", analysis_and_synthesis_node),
    )
    builder.add_node(
        "guardrail",
        logged_node("guardrail", guardrail),
    )
    builder.add_node(
        "tuning",
        logged_node("tuning", tuning),
    )
    builder.add_node(
        "trend_analysis",
        logged_node("trend_analysis", trend_analysis),
    )
    builder.add_node(
        "orchestrator",
        logged_node("orchestrator", orchestrator),
    )
    builder.add_node("end", logged_node("end", end_node))

    builder.add_edge(START, "start")
    builder.add_edge("start", "initialization")
    builder.add_edge("initialization", "code_site_extraction")
    builder.add_edge("code_site_extraction", "analysis_and_synthesis")
    builder.add_edge("analysis_and_synthesis", "guardrail")
    builder.add_edge("guardrail", "tuning")
    builder.add_edge("tuning", "trend_analysis")
    builder.add_conditional_edges(
        "trend_analysis",
        route_after_trend_analysis,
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
        dest="max_tuning_iterations",
        type=int,
        default=5,
        help="Maximum cold-start plus informed tuning batches (default: 5)",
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
    global args
    args = parser.parse_args()
    configure_logger(args.log_file)

    logger.info(
        "event=framework_started app_config=%s tuning_type=%s",
        args.app_config,
        args.tuning_type,
    )
    graph = build_graph()
    try:
        graph.invoke({"message": ""})
    except Exception:
        logger.exception("event=framework_failed")
        raise
    logger.info("event=framework_completed")


if __name__ == "__main__":
    main()
