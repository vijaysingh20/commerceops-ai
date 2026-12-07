from unittest.mock import Mock

import pytest

from langchain_core.messages import AIMessage, ToolMessage, HumanMessage


@pytest.fixture
def routing_module(monkeypatch):
    # Dummy configuration: no real API calls are made.
    monkeypatch.setenv("OPENAI_API_KEY", "test-key")
    monkeypatch.setenv("OPENAI_MODEL", "gpt-5-nano")

    from app import routing

    fake_classifier = Mock()

    fake_classifier.invoke.return_value = (
        routing.Classification(category="shipping")
    )

    monkeypatch.setattr(
        routing,
        "classifier_llm",
        fake_classifier
    )

    monkeypatch.setattr(routing, "MAX_ITERATIONS", 4)
    return routing


def make_tool_call(order_id, call_id):

    return AIMessage(
        content="",
        tool_calls = [
            {
                "name": "get_order_details",
                "args": {"order_id": order_id},
                "id": call_id,
                "type": "tool_call"
            }
        ]
    )


def count_tool_results(result):
    return sum(
        isinstance(message, ToolMessage)
        for message in result["messages"]
    )


def test_normal_execution(routing_module, monkeypatch):

    fake_llm = Mock()

    fake_llm.invoke.side_effect = [
        make_tool_call("ORD-1002", "call_001"),
        AIMessage(content="Your order is delayed.")
    ]

    monkeypatch.setattr(
        routing_module,
        "agent_llm",
        fake_llm
    )

    result = routing_module.graph.invoke(
        {"query": "Where is ORD-1002?"},
        config={"recursion_limit": 30}
    )

    assert result["iterations"] == 2
    assert result["stop_reason"] is None
    assert count_tool_results(result) == 1
    assert fake_llm.invoke.call_count == 2
    assert result["response"] == "Your order is delayed."


def test_duplicate_tool_call(routing_module, monkeypatch):

    fake_llm = Mock()

    fake_llm.invoke.side_effect = [
        make_tool_call("ORD-1002", "call_001"),
        make_tool_call("ORD-1002", "call_002")
    ]

    monkeypatch.setattr(
        routing_module,
        "agent_llm",
        fake_llm
    )

    result = routing_module.graph.invoke(
        {"query": "Where is ORD-1002?"},
        config={"recursion_limit": 30}
    )

    assert result["iterations"] == 2
    assert result["stop_reason"] == "duplicate_tool_call"
    assert count_tool_results(result) == 1
    assert fake_llm.invoke.call_count == 2
    assert len(result["seen_tool_calls"]) == 1


def test_maximum_iterations(routing_module, monkeypatch):

    fake_llm = Mock()

    # Each call has different arguments.
    # Duplicate detection cannot stop this sequence.
    fake_llm.invoke.side_effect = [
        make_tool_call("ORD-1001", "call_001"),
        make_tool_call("ORD-1002", "call_002"),
        make_tool_call("ORD-1003", "call_003"),
        make_tool_call("ORD-1004", "call_004")
    ]

    monkeypatch.setattr(
        routing_module,
        "agent_llm",
        fake_llm
    )

    result = routing_module.graph.invoke(
        {"query": "Investigate my order"},
        config={"recursion_limit": 30}
    )

    assert result["iterations"] == 4
    assert result["stop_reason"] == "max_iterations"
    assert count_tool_results(result) == 4
    assert fake_llm.invoke.call_count == 4
    assert len(result["seen_tool_calls"]) == 4


def test_persistent_conversation(
    routing_module,
    monkeypatch,
    tmp_path
):
    from app.persistence import open_graph, run_ticket

    db_path = tmp_path / "conversation.db"

    thread_id = "customer-A"

    fake_llm = Mock()

    fake_llm.invoke.side_effect = [
        make_tool_call("ORD-1002", "call_001"),
        AIMessage(
            content="Your wireless mouse order is delayed."
        ),
        make_tool_call("ORD-1002", "call_002"),
        AIMessage(
            content="Your wireless mouse order is still delayed"
        )
    ]

    monkeypatch.setattr(
        routing_module,
        "agent_llm",
        fake_llm
    )

    with open_graph(db_path=db_path) as graph:

        first_result = run_ticket(
            graph,
            "Where is ORD-1002?",
            thread_id
        )

        assert first_result["iterations"] == 2
        assert first_result["stop_reason"] is None
        assert count_tool_results(first_result) == 1

    with open_graph(db_path=db_path) as graph:

        second_result = run_ticket(
            graph,
            "Can you check it again?",
            thread_id
        )

        assert second_result["iterations"] == 2
        assert second_result["stop_reason"] is None
        assert count_tool_results(second_result) == 2

        assert len(second_result["seen_tool_calls"]) == 1

    second_turn_input = (
        fake_llm.invoke.call_args_list[2].args[0]
    )

    human_messages = [
        message.content
        for message in second_turn_input
        if isinstance(message, HumanMessage)
    ]

    assert human_messages == [
        "Where is ORD-1002?",
        "Can you check it again?"
    ]

    assert fake_llm.invoke.call_count == 4

    classifier = routing_module.classifier_llm

    assert classifier.invoke.call_count == 2

    classifier_input = (
        classifier.invoke.call_args_list[1].args[0]
    )

    classifier_human_messages = [
        message.content
        for message in classifier_input
        if isinstance(message, HumanMessage)
    ]

    assert classifier_human_messages == [
        "Where is ORD-1002?",
        "Can you check it again?"
    ]

    assert second_result["response"] == (
        "Your wireless mouse order is still delayed"
    )


def test_empty_thread_id(routing_module):

    from app.persistence import thread_config

    with pytest.raises(
        ValueError,
        match="Thread ID must not be empty"
    ):
        thread_config("   ")