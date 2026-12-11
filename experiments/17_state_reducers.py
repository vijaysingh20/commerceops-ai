import operator

from typing import TypedDict, Annotated

from langgraph.graph import StateGraph, START, END


class State(TypedDict):
    findings: Annotated[
        list[str],
        operator.add
    ]


def shipping_node(state: State) -> dict:
    print("[SHIPPING] Investigation completed")

    return {
        "findings": [
            "Order ORD-1002 is delayed."
        ]
    }


def refund_node(state: State) -> dict:
    print("[REFUND] Investigation completed")

    return {
        "findings": [
            "Refund requires human approval."
        ]
    }


def fraud_node(state: State) -> dict:
    print("[FRAUD] Investigation completed")

    return {
        "findings": [
            "Payment status is paid; "
            "no payment-review flag in the mock record."
        ]
    }


def synthesize_node(state: State) -> dict:
    print("\n[SYNTHESIZER] Received findings:")

    for finding in state["findings"]:
        print("-", finding)

    return {}


builder = StateGraph(State)

builder.add_node("shipping", shipping_node)
builder.add_node("refund", refund_node)
builder.add_node("fraud", fraud_node)
builder.add_node("synthesize", synthesize_node)

builder.add_edge(START, "shipping")
builder.add_edge(START, "refund")
builder.add_edge(START, "fraud")

builder.add_edge(
    ["shipping", "refund", "fraud"],
    "synthesize"
)

builder.add_edge("synthesize", END)

graph = builder.compile()


if __name__ == "__main__":
    result = graph.invoke({
        "findings": []
    })

    print("\nFinal state:", result)
