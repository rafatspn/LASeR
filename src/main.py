from typing import TypedDict

from langgraph.graph import END, START, StateGraph


class GraphState(TypedDict):
    message: str


def start_node(state: GraphState) -> GraphState:
    message = "Tuning Started"
    print(message)
    return {"message": message}


def foo_node(state: GraphState) -> GraphState:
    message = "Foo node"
    print(message)
    return {"message": message}


def end_node(state: GraphState) -> GraphState:
    message = "Tuning Ended"
    print(message)
    return {"message": message}


def build_graph():
    builder = StateGraph(GraphState)

    builder.add_node("start", start_node)
    builder.add_node("foo", foo_node)
    builder.add_node("end", end_node)

    builder.add_edge(START, "start")
    builder.add_edge("start", "foo")
    builder.add_edge("foo", "end")
    builder.add_edge("end", END)

    return builder.compile()


def main():
    graph = build_graph()
    graph.invoke({"message": ""})


if __name__ == "__main__":
    main()
