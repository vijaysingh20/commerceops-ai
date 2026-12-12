import operator

from typing import TypedDict, Annotated, Literal, NotRequired

from langgraph.graph import StateGraph, START, END


MAX_DELEGATIONS = 4

Worker = Literal[
    "shipping",
    "refund",
    "fraud",
    "FINISH"
]


class Finding(TypedDict):
    worker: str
    observation: str


class SupervisorState(TypedDict):
    query: str
    next_worker: NotRequired[Worker]
    findings: Annotated[
        list[Finding],
        operator.add
    ]
    delegations: int
    response: NotRequired[str]
    stop_reason: NotRequired[str | None]


def shipping_node(state: SupervisorState) -> dict:
    print("[WORKER] Shipping investigation")

    return {
        "findings": [
            {
                "worker": "shipping",
                "observation": "Order ORD-1002 is delayed."
            }
        ]
    }


def refund_node(state: SupervisorState) -> dict:
    print("[WORKER] Refund investigation")

    return {
        "findings": [
            {
                "worker": "refund",
                "observation": "Refund requires human approval."
            }
        ]
    }


def fraud_node(state: SupervisorState) -> dict:
    print("[WORKER] Fraud investigation")

    return {
        "findings": [
            {
                "worker": "fraud",
                "observation": "No payment-status risk flag in the mock record."
            }
        ]
    }


def supervisor_node(state: SupervisorState) -> dict:
    print("[SUPERVISOR] Evaluating findings")

    delegeations = state["delegations"]

    # Circuit breaker
    if delegeations >= MAX_DELEGATIONS:

        print("[SUPERVSIOR] Delegation limit reached")

        return {
            "next_worker": "FINISH",
            "stop_reason": "max_delegations"
        }

    completed_workers = {
        finding["worker"]
        for finding in state["findings"]
    }

    if "shipping" not in completed_workers:
        next_worker = "shipping"

    elif "refund" not in completed_workers:
        next_worker = "refund"

    elif "fraud" not in completed_workers:
        next_worker = "fraud"

    else:
        print("[SUPERVISOR] Investigation completed")

        return {
            "next_worker": "FINISH"
        }

    print("[SUPERVISOR] Delegating to:", next_worker)

    return {
        "next_worker": next_worker,
        "delegations": delegeations + 1
    }


def route_supervisor(
    state: SupervisorState
) -> Worker:
    return state["next_worker"]


def synthesize_node(state: SupervisorState) -> dict:

    print("[SYNTHESIZER] Combining findings:")

    response = " ".join(
        finding["observation"]
        for finding in state["findings"]
    )

    if state.get("stop_reason"):
        response += (
            " The investigation could not be "
            "fully completed."
        )

    return {
        "response": response
    }


builder = StateGraph(SupervisorState)

builder.add_node("supervisor", supervisor_node)
builder.add_node("shipping", shipping_node)
builder.add_node("refund", refund_node)
builder.add_node("fraud", fraud_node)
builder.add_node("synthesize", synthesize_node)

builder.add_edge(START, "supervisor")

builder.add_conditional_edges(
    "supervisor",
    route_supervisor,
    {
        "shipping": "shipping",
        "refund": "refund",
        "fraud": "fraud",
        "FINISH": "synthesize"
    }
)
builder.add_edge("shipping", "supervisor")
builder.add_edge("refund", "supervisor")
builder.add_edge("fraud", "supervisor")
builder.add_edge("synthesize", END)

graph = builder.compile()

if __name__ == "__main__":

    result = graph.invoke(
        {
            "query": (
                "Where is ORD-1002? "
                "Can I get a refund?"
            ),
            "findings": [],
            "delegations": 0,
            "stop_reason": None
        },
        config={
            "recursion_limit": 30
        }
    )

    print("\n--- Final Result ---")

    print("Response:", result["response"])

    print("Delegations:", result["delegations"])

    print("Stop reason:", result["stop_reason"])

    print("\nFindings:", result["findings"])