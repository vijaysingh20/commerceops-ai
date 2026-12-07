from typing import TypedDict

from langgraph.graph import StateGraph, START, END
from langgraph.checkpoint.sqlite import SqliteSaver


class CounterState(TypedDict):
    count: int


def increment(state: CounterState) -> dict:
    return {
        "count": state.get("count", 0) + 1
    }


def create_builder():
    builder = StateGraph(CounterState)

    builder.add_node("increment", increment)

    builder.add_edge(START, "increment")
    builder.add_edge("increment", END)

    return builder


def make_config(thread_id):
    return {
        "configurable": {
            "thread_id": thread_id
        }
    }


def test_persistence_across_connections(tmp_path):
    db_path = str(tmp_path / "test.db")

    config = make_config("customer-A")

    with SqliteSaver.from_conn_string(
        db_path
    ) as saver:
        graph = create_builder().compile(
            checkpointer=saver
        )

        result = graph.invoke({}, config)

        assert result["count"] == 1


    with SqliteSaver.from_conn_string(
        db_path
    ) as saver:
        graph = create_builder().compile(
            checkpointer=saver
        )

        result = graph.invoke({}, config)

        assert result["count"] == 2



def test_thread_isolation(tmp_path):
    db_path = str(tmp_path / "test.db")

    with SqliteSaver.from_conn_string(
        db_path
    ) as saver:
        graph = create_builder().compile(
            checkpointer=saver
        )

        config_a = make_config("customer-A")
        config_b = make_config("customer-B")

        graph.invoke({}, config_a)
        graph.invoke({}, config_a)

        result_b = graph.invoke({}, config_b)

        assert result_b["count"] == 1

        snapshot_a = graph.get_state(config_a)
        assert snapshot_a.values["count"] == 2


def test_checkpoint_history(tmp_path):
    db_path = str(tmp_path / "test.db")

    config = make_config("customer-A")

    with SqliteSaver.from_conn_string(
        db_path
    ) as saver:
        graph = create_builder().compile(
            checkpointer=saver
        )

        graph.invoke({}, config)
        graph.invoke({}, config)

        history = list(
            graph.get_state_history(config)
        )

        counts = [
            checkpoint.values.get("count")
            for checkpoint in history
        ]

        assert 1 in counts
        assert 2 in counts
        assert history[0].values["count"] == 2