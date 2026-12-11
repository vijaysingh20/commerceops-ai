from typing import TypedDict, NotRequired

from langgraph.graph import StateGraph, START, END


class State(TypedDict):
    number: int
    result: NotRequired[int]


def double_number(state: State) -> dict:
    print("[CHILD] Double number")

    return {
        "number": state["number"] * 2
    }


def add_ten(state: State) -> dict:
    print("[CHILD] Add ten")

    return {
        "number": state["number"] + 10
    }


def subtract_three(state: State) -> dict:
    print("[CHILD] Subtract three")

    return {
        "number": state["number"] - 3
    }


def prepare_node(state: State) -> dict:
    print("[PARENT] Prepare")

    return {
        "number": state["number"] + 1
    }


def finalize_node(state: State) -> dict:
    print("[PARENT] Finalize")

    return {
        "number": state["number"]
    }


child_builder = StateGraph(State)

child_builder.add_node("double", double_number)
child_builder.add_node("add_ten", add_ten)
child_builder.add_node("subtract_three", subtract_three)

child_builder.add_edge(START, "double")
child_builder.add_edge("double", "add_ten")
child_builder.add_edge("add_ten", "subtract_three")
child_builder.add_edge("subtract_three", END)

child_graph = child_builder.compile()


parent_builder = StateGraph(State)

parent_builder.add_node("prepare", prepare_node)
parent_builder.add_node("child", child_graph)
parent_builder.add_node("finalize", finalize_node)

parent_builder.add_edge(START, "prepare")
parent_builder.add_edge("prepare", "child")
parent_builder.add_edge("child", "finalize")
parent_builder.add_edge("finalize", END)

parent_graph = parent_builder.compile()


if __name__ == "__main__":

    print("\n--- Child graph independently ---")

    child_result = child_graph.invoke(
        {"number": 5}
    )

    print(child_result)

    print("\n--- Parent graph ---")

    parent_result = parent_graph.invoke(
        {"number": 5}
    )

    print(parent_result)
