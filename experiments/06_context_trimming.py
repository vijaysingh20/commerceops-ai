from langchain_core.messages import (
    HumanMessage,
    AIMessage,
    ToolMessage
)

from app.context import split_history


messages = [
    HumanMessage(content="Hello, I need order support."),
    AIMessage(content="How can I help?"),

    HumanMessage(
        content="Check ORD-1002 and the refund policy."
    ),

    AIMessage(
        content="",
        tool_calls=[
            {
                "name": "get_order_details",
                "args": {"order_id": "ORD-1002"},
                "id": "call_001",
                "type": "tool_call"
            },
            {
                "name": "search_policy",
                "args": {"topic": "refund"},
                "id": "call_002",
                "type": "tool_call"
            }
        ]
    ),

    ToolMessage(
        content="Wireless Mouse, INR 799, delayed",
        tool_call_id="call_001"
    ),

    ToolMessage(
        content="Refunds require human approval.",
        tool_call_id="call_002"
    ),

    AIMessage(
        content="Your order is delayed. Refunds require review."
    ),

    HumanMessage(
        content="How much did I pay for it?"
    )
]


if __name__ == "__main__":
    older, recent = split_history(
        messages,
        keep_turns=3
    )

    print("Original count:", len(messages))
    print("Older count:", len(older))
    print("Recent count:", len(recent))

    print("\n--- Older messages ---")

    for message in older:
        print(type(message).__name__, message.content)

    print("\n--- Recent messages ---")

    for message in recent:
        print(type(message).__name__, message.content)


    # assert len(older) == 2
    # assert len(recent) == 6
    # assert isinstance(recent[0], HumanMessage)
    # assert older + recent == messages