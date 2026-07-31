from typing import TypedDict

import argparse
from langgraph.graph import END, START, StateGraph

from utils import read_yaml_file


class GraphState(TypedDict):
    message: str
    app_config: dict

def start_node(state: GraphState) -> GraphState:
    message = "Tuning Started"
    print(message)
    return {"message": message}


def orchestrator(state: GraphState) -> GraphState:
    app_config = read_yaml_file(args.app_config)
    return {"message": "Inside Orchestrator node", "app_config": app_config}


def end_node(state: GraphState) -> GraphState:
    app_config = state.get("app_config", {})
    print("Tuning Completed. Final Application Configuration:", app_config)
    return {"app_config": app_config}


def build_graph():
    builder = StateGraph(GraphState)

    builder.add_node("start", start_node)
    builder.add_node("orchestrator", orchestrator)
    builder.add_node("end", end_node)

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
    global args
    args = parser.parse_args()
    graph = build_graph()
    graph.invoke({"message": ""})


if __name__ == "__main__":
    main()
