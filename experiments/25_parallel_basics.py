import operator

from time import sleep, perf_counter

from typing import (
    TypedDict,
    Annotated,
    NotRequired
)

from langgraph.graph import (
    StateGraph,
    START,
    END
)


class Finding(TypedDict):
    worker: str
    observation: str


class ParallelState(TypedDict):
    query: str
    findings: Annotated[
        list[Finding],
        operator.add
    ]
    response: NotRequired[str]


def shipping_node(state: ParallelState) -> dict:

    print("[SHIPPING] Started:", flush=True)

    sleep(3)

    print("[SHIPPING] Completed:", flush=True)

    return {
        "findings": [
            {
                "worker": "shipping",
                "observation": (
                    "Order ORD-1002 is delayed."
                )
            }
        ]
    }


def product_node(state: ParallelState) -> dict:

    print("[PRODUCT] Started:", flush=True)

    sleep(2)

    print("[PRODUCT] Completed:", flush=True)

    return {
        "findings": [
            {
                "worker": "product",
                "observation": (
                    "The tablet is in stock."
                )
            }
        ]
    }


def fraud_node(state: ParallelState) -> dict:

    print("[FRAUD] Started")

    sleep(4)

    print("[FRAUD Completed")

    return {
        "findings": [
            {
                "worker": "fraud",
                "observation": (
                    "There is not fraud detected."
                )
            }
        ]
    }


def synthesize_node(state: ParallelState) -> dict:

    print("[SYNTHESIZER] Started")

    observations = [
        finding["observation"]
        for finding in state["findings"]
    ]

    response = "\n".join(observations)

    return {
        "response": response
    }


def build_sequential_graph():

    builder = StateGraph(ParallelState)

    builder.add_node("shipping", shipping_node)
    builder.add_node("product", product_node)
    builder.add_node("fraud", fraud_node)
    builder.add_node("synthesize", synthesize_node)

    builder.add_edge(START, "shipping")
    builder.add_edge("shipping", "product")
    builder.add_edge("product", "fraud")
    builder.add_edge("fraud", "synthesize")
    builder.add_edge("synthesize", END)

    return builder.compile()


def build_parallel_graph():

    builder = StateGraph(ParallelState)

    builder.add_node("shipping", shipping_node)
    builder.add_node("product", product_node)
    builder.add_node("fraud", fraud_node)
    builder.add_node("synthesize", synthesize_node)

    builder.add_edge(START, "shipping")
    builder.add_edge(START, "product")
    builder.add_edge(START, "fraud")

    builder.add_edge(
        ["shipping", "product", "fraud"],
        "synthesize"
    )

    builder.add_edge("synthesize", END)

    return builder.compile()


def run_experiment(name: str, graph):

    print("\n" + "=" * 50)
    print(name)
    print("=" * 50)

    initial_state = {
        "query": (
            "Where is ORD-1002, "
            "and is the Tablet in stock? and is there any fraud?"
        ),
        "findings": []
    }

    started = perf_counter()

    result = graph.invoke(
        initial_state,
        config={
            "max_concurrency": 2
        }
    )

    elapsed = perf_counter() - started

    print("\nFindings:")

    for finding in result["findings"]:
        print(finding)

    print("\nResponse:")
    print(result["response"])

    print(f"\nExecution time: {elapsed:.2f}s")

    return elapsed


if __name__ == "__main__":

    sequential_time = run_experiment(
        "SEQUENTIAL EXECUTION",
        build_sequential_graph()
    )

    parallel_time = run_experiment(
        "PARALLEL EXECUTION",
        build_parallel_graph()
    )

    print("\n--- COMPARISON ---")

    print(
        f"Sequential: {sequential_time:.2f}s"
    )

    print(
        f"Parallel: {parallel_time:.2f}s"
    )

    print(
        f"Time saved: "
        f"{sequential_time - parallel_time:.2f}s"
    )

    print(
        f"Speedup: "
        f"{sequential_time / parallel_time:.2f}x"
    )