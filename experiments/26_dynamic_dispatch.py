import operator

from time import sleep, perf_counter

from typing import (
    TypedDict,
    Annotated,
    Literal,
    NotRequired
)

from langgraph.graph import (
    StateGraph,
    START,
    END
)

from langgraph.types import Send


Worker = Literal[
    "shipping",
    "product",
    "refund",
    "fraud"
]


class Assignment(TypedDict):
    task_id: int
    worker: Worker
    task: str


class Finding(TypedDict):
    task_id: int
    worker: Worker
    observation: str


class DispatchState(TypedDict):
    query: str
    assignments: NotRequired[list[Assignment]]
    findings: Annotated[
        list[Finding],
        operator.add
    ]
    response: NotRequired[str]


class WorkerInput(TypedDict):
    query: str
    assignment: Assignment


def planner_node(state: DispatchState) -> dict:

    print("[PLANNER] Planning investigations")

    query = state["query"].lower()

    assignments: list[Assignment] = []

    if "delivery" in query or "where" in query:
        assignments.append({
            "task_id": len(assignments) + 1,
            "worker": "shipping",
            "task": "investigate delivery status."
        })

    if (
        "stock" in query or "warranty" in query
    ):
        assignments.append({
            "task_id": len(assignments) + 1,
            "worker": "product",
            "task": "Investigate product information."
        })

    if (
        "refund" in query or "money back" in query
    ):
        assignments.append({
            "task_id": len(assignments) + 1,
            "worker": "refund",
            "task": "Investigate refund information."
        })

    if (
        "fraud" in query or "unauthorized" in query
    ):
        assignments.append({
            "task_id": len(assignments) + 1,
            "worker": "fraud",
            "task": "Investigate payment risk."
        })

    print(
        "[PLANNER] Assignments:", len(assignments)
    )

    return {
        "assignments": assignments
    }


def dispatch_workers(
    state: DispatchState
) -> list[Send] | Literal["synthesize"]:
    
    assignments = state.get(
        "assignments", []
    )

    if not assignments:
        return "synthesize"

    return [
        Send(
            "worker",
            {
                "query": state["query"],
                "assignment": assignment
            }
        )
        for assignment in assignments
    ]


WORKER_DELAYS = {
    "shipping": 3,
    "product": 2,
    "refund": 3,
    "fraud": 4
}

WORKER_OBSERVATIONS = {
    "shipping": "Order ORD-1002 is delayed.",

    "product": "The Tablet is in stock.",

    "refund": "Refund eligibility requires further verification.",

    "fraud": (
        "No current payment-status risk "
        "flag was found."
    )
}


def worker_node(state: WorkerInput) -> dict:
    print("Worker input keys:", list(state.keys()))
    assignment = state["assignment"]
    worker = assignment["worker"]
    task_id = assignment["task_id"]

    print(
        f"[{worker.upper()}] "
        f"Starting task {task_id}",
        flush=True
    )

    sleep(WORKER_DELAYS[worker])

    observation = WORKER_OBSERVATIONS[worker]

    print(
        f"[{worker.upper()}] "
        f"Completed task {task_id}",
        flush=True
    )

    finding: Finding = {
        "task_id": task_id,
        "worker": worker,
        "observation": observation
    }

    return {
        "findings": [finding]
    }


def synthesize_node(
    state: DispatchState
) -> dict:

    print("[SYNTHESIZER] Started")

    findings = state["findings"]

    if not findings:
        return {
            "response": (
                "Please provide an e-commerece "
                "support related query."
            )
        }

    ordered_findings = sorted(
        findings,
        key=lambda finding:finding["task_id"]
    )

    observations = [
        finding["observation"]
        for finding in ordered_findings
    ]

    return {
        "response": "\n".join(observations)
    }


def build_dispatch_graph():
    builder = StateGraph(DispatchState)

    builder.add_node("planner", planner_node)
    builder.add_node("worker", worker_node, input_schema=WorkerInput)
    builder.add_node("synthesize", synthesize_node)

    builder.add_edge(START, "planner")
    builder.add_conditional_edges(
        "planner",
        dispatch_workers,
        ["worker", "synthesize"]
    )
    builder.add_edge("worker", "synthesize")
    builder.add_edge("synthesize", END)

    return builder.compile()


def main():

    graph = build_dispatch_graph()

    queries = [
        "Where is ORD-1002?",

        "Where is ORD-1002 and "
        "is the Tablet in stock?",

        "Where is ORD-1002, "
        "is the Tablet in stock, "
        "and is there a fraud flag on ORD-1005?",

        "Tell me a joke.",

        "Refund eligibility for my bought item."
    ]

    for query in queries:

        print("\n" + "=" * 60)

        print("Query:", query)

        started = perf_counter()

        result = graph.invoke(
            {
                "query": query,
                "findings": []
            },
            config={
                "max_concurrency": 3
            }
        )

        elapsed = perf_counter() - started

        print("\nAssignments:", result["assignments"])

        print("\nFindings:", result["findings"])

        print("\nResponse:", result["response"])

        print(f"\nExecution time: {elapsed:.2f}s")


if __name__ == "__main__":
    main()