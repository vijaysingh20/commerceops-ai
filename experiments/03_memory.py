from typing import TypedDict

from langgraph.graph import StateGraph, START, END
from langgraph.checkpoint.memory import InMemorySaver


class CounterState(TypedDict):
    count: int


def increment(state: CounterState) -> dict:
    current_count = state.get('count', 0)
    return {
        "count": current_count + 1
    }

builder = StateGraph(CounterState)
builder.add_node("increment", increment)
builder.add_edge(START, "increment")
builder.add_edge("increment", END)

checkpointer = InMemorySaver()
graph = builder.compile(
    checkpointer=checkpointer
)


if __name__ == "__main__":
    config_a = {
        "configurable": {
            "thread_id": "thread-A"
        }
    }

    config_b = {
        "configurable": {
            "thread_id": "thread-B"
        }
    }

    print("Thread A:", graph.invoke(
        {"count": 0}, config_a
    ))

    print("Thread A:", graph.invoke(
        {}, config_a
    ))

    print("Thread A:", graph.invoke(
        {}, config_a
    ))

    print("Thread B:", graph.invoke(
        {"count": 0}, config_b
    ))