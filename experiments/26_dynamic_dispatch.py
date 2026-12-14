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


worker = Literal[
    "shipping",
    "product",
    "fraud"
]


class Assignment(TypedDict):
    task_id: int
    worker: worker
    task: str


class Finding(TypedDict):
    task_id: int
    worker: worker
    observation: str


class DispatchState(TypedDict):
    query: str
    assignments: NotRequired[list[Assignment]]
    findings: Annotated[
        list[Finding],
        operator.add
    ]
    response: str


class WorkerInput(TypedDict):
    query: str
    assignment: Assignment


def planner_mode(state: DispatchState) -> dict:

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