from typing import TypedDict

from langgraph.graph import StateGraph, START, END
from langgraph.checkpoint.sqlite import SqliteSaver


class CounterState(TypedDict):
    count: int


def increment(state: CounterState) -> dict:

    return {
        "count": state.get("count", 0) + 1 
    }


builder = StateGraph(CounterState)
builder.add_node("increment", increment)

builder.add_edge(START, "increment")
builder.add_edge("increment", END)


if __name__ == "__main__":
    config = {
        "configurable": {
            "thread_id": "counter-demo"
        }
    }

    with SqliteSaver.from_conn_string(
        "experiment_checkpoints.db"
    ) as checkpointer:
        graph = builder.compile(
            checkpointer=checkpointer
        )

        result = graph.invoke({}, config)

        print("Persistent count:", result["count"])