
from unittest.mock import Mock

import pytest

from langchain_core.messages import (
    HumanMessage,
    AIMessage,
    ToolMessage
)

from app.agents.shipping import build_shipping_graph
from app.agents.refund import build_refund_graph
from app.agents.product import build_product_graph
from app.agents.fraud import build_fraud_graph


@pytest.mark.parametrize(
    "factory, expected_tools, tool_name, arguments, expected_result",
    [
        (
            build_shipping_graph,
            {
                "get_order_details",
                "get_shipping_policy"
            },
            "get_order_details",
            {"order_id": "ORD-1002"},
            "delayed"
        ),
        (
            build_refund_graph,
            {
                "get_order_details",
                "get_refund_policy",
                "assess_fraud_risk"
            },
            "get_refund_policy",
            {},
            "approval"
        ),
        (
            build_product_graph,
            {
                "get_order_details",
                "get_product_details",
                "get_product_policy"
            },
            "get_product_details",
            {"product_name": "wireless mouse"},
            "250"
        ),
        (
            build_fraud_graph,
            {
                "get_order_details",
                "assess_fraud_risk",
                "get_fraud_policy"
            },
            "assess_fraud_risk",
            {"order_id": "ORD-1005"},
            "high"
        )
    ]
)
def test_specialist_execution(
    factory,
    expected_tools,
    tool_name,
    arguments,
    expected_result
):

    fake_model = Mock()
    fake_agent = Mock()

    fake_model.bind_tools.return_value = fake_agent

    fake_agent.invoke.side_effect = [
        AIMessage(
            content="",
            tool_calls=[
                {
                    "name": tool_name,
                    "args": arguments,
                    "id": "call_001",
                    "type": "tool_call"
                }
            ]
        ),
        AIMessage(
            content="The lookup is complete."
        )
    ]

    graph = factory(fake_model)

    # Verify exact tool permissions
    bound_tools = (
        fake_model.bind_tools.call_args.args[0]
    )

    assert {
        tool.name for tool in bound_tools
    } == expected_tools

    # Execute specialist independently
    result = graph.invoke({
        "messages": [
            HumanMessage(
                content="Investigate this request."
            )
        ],
        "iterations": 0,
        "seen_tool_calls": [],
        "stop_reason": None
    })

    # Extract executed tool results
    tool_messages = [
        message
        for message in result["messages"]
        if isinstance(message, ToolMessage)
    ]

    assert len(tool_messages) == 1

    assert tool_messages[0].name == tool_name

    assert tool_messages[0].tool_call_id == "call_001"

    assert expected_result in str(
        tool_messages[0].content
    ).lower()

    # Verify execution state
    assert result["iterations"] == 2

    assert result["stop_reason"] is None

    assert fake_agent.invoke.call_count == 2

    assert result["response"] == (
        "The lookup is complete."
    )


@pytest.mark.parametrize(
    "factory, forbidden_tool",
    [
        (
            build_shipping_graph,
            "assess_fraud_risk"
        ),
        (
            build_refund_graph,
            "get_product_details"
        ),
        (
            build_product_graph,
            "assess_fraud_risk"
        ),
        (
            build_fraud_graph,
            "get_product_details"
        )
    ]
)
def test_unauthorized_tool(
    factory,
    forbidden_tool
):

    fake_model = Mock()
    fake_agent = Mock()

    fake_model.bind_tools.return_value = fake_agent

    # Simulate a batch containing one permitted
    # and one forbidden tool call
    fake_agent.invoke.return_value = AIMessage(
        content="",
        tool_calls=[
            {
                "name": "get_order_details",
                "args": {"order_id": "ORD-1002"},
                "id": "allowed_001",
                "type": "tool_call"
            },
            {
                "name": forbidden_tool,
                "args": {},
                "id": "forbidden_001",
                "type": "tool_call"
            }
        ]
    )

    graph = factory(fake_model)

    events = list(
        graph.stream(
            {
                "messages": [
                    HumanMessage(
                        content="Investigate ORD-1002."
                    )
                ],
                "iterations": 0,
                "seen_tool_calls": [],
                "stop_reason": None
            },
            stream_mode="updates"
        )
    )

    # Verify that neither tool was executed
    assert not any(
        "tools" in event
        for event in events
    )

    agent_update = events[0]["agent"]

    assert agent_update["stop_reason"] == (
        "unauthorized_tool_call"
    )

    # Rejected AI message must not enter state
    assert "messages" not in agent_update

    # Verify graceful escalation
    assert "escalate" in events[-1]

    assert fake_agent.invoke.call_count == 1


def test_invalid_tool_call():

    fake_model = Mock()
    fake_agent = Mock()

    fake_model.bind_tools.return_value = fake_agent

    # Simulate malformed JSON arguments
    fake_agent.invoke.return_value = AIMessage(
        content="",
        invalid_tool_calls=[
            {
                "name": "get_order_details",
                "args": "{",
                "id": "invalid_001",
                "error": "Invalid JSON",
                "type": "invalid_tool_call"
            }
        ]
    )

    graph = build_shipping_graph(fake_model)

    result = graph.invoke({
        "messages": [
            HumanMessage(
                content="Check my order."
            )
        ],
        "iterations": 0,
        "seen_tool_calls": [],
        "stop_reason": None
    })

    assert result["stop_reason"] == (
        "invalid_tool_call"
    )

    assert result["iterations"] == 1

    # Verify that no tool was executed
    assert not any(
        isinstance(message, ToolMessage)
        for message in result["messages"]
    )

    assert fake_agent.invoke.call_count == 1
