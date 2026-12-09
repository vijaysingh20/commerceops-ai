import json

from unittest.mock import Mock

import pytest

from langchain_core.messages import (
    HumanMessage,
    AIMessage,
    ToolMessage,
    RemoveMessage
)

from langgraph.graph.message import add_messages

from app.context import (
    split_history,
    build_summary_update
)


@pytest.fixture
def conversation():

    return [
        HumanMessage(
            content="Where is ORD-1002?",
            id="m1"
        ),
        AIMessage(
            content="",
            id="m2",
            tool_calls=[
                {
                    "name": "get_order_details",
                    "args": {
                        "order_id": "ORD-1002"
                    },
                    "id": "call_001",
                    "type": "tool_call"
                }
            ]
        ),
        ToolMessage(
            content="Wireless Mouse, INR 799, delayed",
            tool_call_id="call_001",
            id="m3"
        ),
        AIMessage(
            content="Your order is delayed.",
            id="m4"
        ),
        HumanMessage(
            content="What is the warranty?",
            id="m5"
        ),
        AIMessage(
            content="The warranty is 12 months.",
            id="m6"
        ),
        HumanMessage(
            content="Can I return it?",
            id="m7"
        )
    ]


def test_split_history(conversation):
    older, recent = split_history(
        conversation,
        keep_turns=2
    )

    assert len(older) == 4
    assert len(recent) == 3

    assert older == conversation[:4]
    assert recent == conversation[4:]

    assert isinstance(recent[0], HumanMessage)

    assert older + recent == conversation


def test_skip_short_history(conversation):
    summarizer = Mock()

    update = build_summary_update(
        messages=conversation[4:],
        previous_summary="",
        summarizer=summarizer
    )

    assert update == {}

    summarizer.invoke.assert_not_called()


def test_invalid_keep_turns(conversation):
    with pytest.raises(
        ValueError,
        match="keep_turns must be atleast 1"
    ):
        split_history(
            conversation,
            keep_turns=0
        )



def test_summary_update(conversation):
    summarizer = Mock()

    summarizer.invoke.return_value = AIMessage(
        content=(
            "Customer is investigating ORD-1002. "
            "The previous tool lookup reported "
            "a delayed wireless mouse order "
            "costing INR 799"
        )
    )

    previous_summary = "Customer needs order support."

    update = build_summary_update(
        messages=conversation,
        previous_summary=previous_summary,
        summarizer=summarizer
    )

    summarizer.invoke.assert_called_once()

    model_input = (
        summarizer.invoke.call_args.args[0]
    )

    payload = json.loads(
        model_input[1].content
    )

    assert payload["previous_summary"] == previous_summary

    assert len(payload["older_messages"]) == 4

    assert payload["older_messages"][0]["content"] == (
        "Where is ORD-1002?"
    )

    # Verify tool information survives serialization
    assert payload["older_messages"][1]["tool_calls"][0]["id"] == (
        "call_001"
    )

    assert payload["older_messages"][2]["tool_call_id"] == (
        "call_001"
    )

    # Verify recent messages are excluded
    expected_contents = [
        message.content
        for message in conversation[:4]
    ]

    actual_contents = [
        message["content"]
        for message in payload["older_messages"]
    ]

    assert actual_contents == expected_contents

    # Verify summary update
    assert "ORD-1002" in update["summary"]

    # Verify deletion instructions
    assert all(
        isinstance(message, RemoveMessage)
        for message in update["messages"]
    )

    removed_ids = [
        message.id
        for message in update["messages"]
    ]

    assert removed_ids == ["m1", "m2", "m3", "m4"]

    # Apply the actual LangGraph reducer
    remaining = add_messages(
        conversation,
        update["messages"]
    )

    assert remaining == conversation[4:]

    assert len(remaining) == 3



def test_empty_summary(conversation):
    summarizer = Mock()

    summarizer.invoke.return_value = AIMessage(
        content=""
    )

    original_message = conversation.copy()

    with pytest.raises(
        ValueError,
        match="Summarizer returned an empty summary"
    ):
        build_summary_update(
            messages=conversation,
            previous_summary="",
            summarizer=summarizer
        )

    assert conversation == original_message


def test_summarizer_failure(conversation):
    summarizer = Mock()

    summarizer.invoke.side_effect = RuntimeError(
        "Summarizer unavailable"
    )

    with pytest.raises(RuntimeError, match="Summarizer unavailable"):
        build_summary_update(
            messages=conversation,
            previous_summary="",
            summarizer=summarizer
        )
