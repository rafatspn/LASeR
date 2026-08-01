import argparse
import logging
from collections.abc import Callable
from functools import wraps
from time import perf_counter
from typing import Any, TypedDict

from langgraph.graph import END, START, StateGraph

from logging_utils import LOGGER_NAME, configure_logger
from initialize import read_yaml_file, read_source_codes


logger = logging.getLogger(LOGGER_NAME)


class GraphState(TypedDict):
    message: str
    app_config: dict
    source_code: dict[str, str]
    hardware: dict[str, Any]
    metadata: dict[str, Any]
    tuning_parameters: list[str]
    search_space: dict[str, Any]
    compiler_report: dict[str, Any]


def start_node(state: GraphState) -> GraphState:
    message = "Tuning Started"
    logger.info("event=tuning_started")
    return {"message": message}


def initialization_node(state: GraphState) -> GraphState:
    start_time = perf_counter()
    try:
        app_config = read_yaml_file(args.app_config)
        kernel_config = app_config["kernel"]
        source_code = ''# read_source_codes(kernel_config["source"]["file"])
        hardware = kernel_config["hardware"]
        metadata = kernel_config["tuning"]
        search_space = kernel_config["tuning_parameters"]
        tuning_parameters = list(search_space.keys())

        logger.info("event=configuration_loaded path=%s", args.app_config)
        logger.info(
            "event=source_code_loaded source_code_keys=%s",
            sorted(source_code),
        )
        logger.info(
            "event=hardware_loaded hardware_keys=%s",
            sorted(hardware.keys()),
        )
        logger.info(
            "event=tuning_configuration_loaded metadata_keys=%s "
            "tuning_parameters=%s",
            sorted(metadata.keys()),
            tuning_parameters,
        )
        return {
            "message": "Initialization completed",
            "app_config": app_config,
            "source_code": source_code,
            "hardware": hardware,
            "metadata": metadata,
            "tuning_parameters": tuning_parameters,
            "search_space": search_space,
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
    global args
    args = parser.parse_args()
    configure_logger(args.log_file)

    logger.info("event=framework_started app_config=%s", args.app_config)
    graph = build_graph()
    try:
        graph.invoke({"message": ""})
    except Exception:
        logger.exception("event=framework_failed")
        raise
    logger.info("event=framework_completed")


if __name__ == "__main__":
    main()
