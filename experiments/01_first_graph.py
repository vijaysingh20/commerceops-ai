from typing import TypedDict
from langgraph.graph import StateGraph, START, END


class SupportState(TypedDict):
    query: str
    category: str
    response: str


def classify_node(state: SupportState) -> dict:
    print("Executing classify_node")

    query = state["query"].lower()

    if any(word in query for word in [
        "unauthorized", "fraud", "suspicious"
    ]):
        category = "fraud"

    elif any(word in query for word in [
        "refund", "money back", "reimbursement"
    ]):
        category = "refund"

    elif any(word in query for word in [
        "damaged", "broken", "product", "defective"
    ]):
        category = "product"

    elif any(word in query for word in [
        "delivery", "shipping", "courier",
        "package", "tracking"
    ]):
        category = "shipping"

    else:
        category = "unknown"

    return {"category": category}


def response_node(state: SupportState) -> dict:
    print("Executing response_node")

    category = state["category"]

    return {
        "response": f"Your query belongs to {category} support."
    }


def validate_node(state: SupportState) -> dict:
    print("Executing validate_node")

    query = state["query"]

    if query.strip() == "":
        raise ValueError("Query must not be empty")
    return {}

builder = StateGraph(SupportState)

builder.add_node("validate", validate_node)
builder.add_node("classify", classify_node)
builder.add_node("respond", response_node)

builder.add_edge(START, "validate")
builder.add_edge("validate", "classify")
builder.add_edge("classify", "respond")
builder.add_edge("respond", END)

graph = builder.compile()


if __name__ == "__main__":

    test_cases = [
        ("Where is my delivery?", "shipping"),
        ("I want my money back", "refund"),
        ("My product is damaged", "product"),
        ("Someone placed an unauthorized order", "fraud"),
        ("What is the weather today?", "unknown"),
    ]

    for query, expected in test_cases:

        result = graph.invoke({
            "query": query,
            "category": "",
            "response": ""
        })

        actual = result["category"]

        assert actual == expected, (
            f"Expected {expected}, got {actual}"
        )

        print(f"PASS: {query} -> {actual}")

    initial_state = {
        "query": "I want a refund",
        "category": "",
        "response": ""
    }

    for event in graph.stream(
        initial_state,
        stream_mode="updates"
    ):
        print("stream mode updates: ", event)

    initial_state = {
        "query": "I want a refund",
        "category": "",
        "response": ""
    }

    for event in graph.stream(
        initial_state,
        stream_mode="values"
    ):
        print("stream mode values: ", event)