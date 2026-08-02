import argparse
import logging
from collections.abc import Callable
from functools import wraps
from time import perf_counter
from typing import Any, TypedDict

from langgraph.graph import END, START, StateGraph

from logging_utils import LOGGER_NAME, configure_logger
from initialize import (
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
        source_code = ''# read_source_codes(kernel_config["source"]["file"])
        compiler_flags = kernel_config.get("execution", {}).get(
            "baseline_compile_flags",
            source_config.get("compile_flags", []),
        )
        compiler_report = generate_compiler_details(
            source_file=source_config["file"],
            compile_flags=compiler_flags,
            include_dirs=source_config.get("include_dirs", []),
        )
        if args.tuning_type == "online":
            hardware = get_hardware_details()
            hardware_source = "detected"
        else:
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
        }
    finally:
        elapsed_seconds = perf_counter() - start_time
        logger.info(
            "event=initialization_timer elapsed_seconds=%.6f",
            elapsed_seconds,
        )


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
    logger.info(
        "event=tuning_completed configuration_keys=%s",
        state,
    )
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
        "orchestrator",
        logged_node("orchestrator", orchestrator),
    )
    builder.add_node("end", logged_node("end", end_node))

    builder.add_edge(START, "start")
    builder.add_edge("start", "initialization")
    builder.add_edge("initialization", "orchestrator")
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
