from langchain_core.messages import (
    HumanMessage,
    AIMessage,
    RemoveMessage
)

from langgraph.graph.message import add_messages

messages = [
    HumanMessage(
        content="Where is ORD-1002?",
        id="m1"
    ),

    AIMessage(
        content="Your order is delayed.",
        id="m2"
    )
]

updates = [
    RemoveMessage(id="m1"),
    RemoveMessage(id="m2"),

    HumanMessage(
        content="What is the refund policy?",
        id="m3"
    )
]

result = add_messages(messages, updates)

print("Original count:", len(messages))
print("Updated count:", len(result))

for message in result:
    print(message.id, message.content)