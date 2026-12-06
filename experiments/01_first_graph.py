from typing import TypedDict
from langgraph.graph import StateGraph, START, END


class SupportState(StateGraph):
    query: str
    category: str
    response: str


def classify_node(state: SupportState) -> dict:
    print("Executing classify_node")

    query = state["query"].lower()

    if "refund" in query:
        category = "refund"
    elif "product" in query:
        category = "product"
    elif "unauthorized" in query:
        category = "fraud"
    elif "delivery" in query:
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
    query = state["query"]

    if query.strip() == "":
        raise ValueError("Query must not be empty")
    return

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
    result = graph.invoke({
        "query": "The courier says my package arrived, but I never received it. I need my money back.",
        "category": "",
        "response": ""
    })

    print("\nFinal state:")
    print(result)