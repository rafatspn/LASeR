import argparse
import logging
from collections.abc import Callable
from functools import wraps
from time import perf_counter
from typing import Any, TypedDict

from langgraph.graph import END, START, StateGraph

from logging_utils import LOGGER_NAME, configure_logger
from utils import read_yaml_file, read_source_codes


logger = logging.getLogger(LOGGER_NAME)


class GraphState(TypedDict):
    message: str
    app_config: dict


def start_node(state: GraphState) -> GraphState:
    message = "Tuning Started"
    logger.info("event=tuning_started")
    return {"message": message}


def orchestrator(state: GraphState) -> GraphState:
    start_time = perf_counter()
    try:
        app_config = read_yaml_file(args.app_config)
        source_code = read_source_codes(app_config['kernel']['source']['file'])
        logger.info("event=source_code_loaded source_code_keys=%s", source_code)
        logger.info("event=configuration_loaded path=%s", args.app_config)
        return {"message": "Inside Orchestrator node", "app_config": app_config}
    finally:
        elapsed_seconds = perf_counter() - start_time
        logger.info(
            "event=orchestrator_timer elapsed_seconds=%.6f",
            elapsed_seconds,
        )


def end_node(state: GraphState) -> GraphState:
    app_config = state.get("app_config", {})
    logger.info(
        "event=tuning_completed configuration_keys=%s",
        sorted(app_config.keys()),
    )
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
        "orchestrator",
        logged_node("orchestrator", orchestrator),
    )
    builder.add_node("end", logged_node("end", end_node))

    builder.add_edge(START, "start")
    builder.add_edge("start", "orchestrator")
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
