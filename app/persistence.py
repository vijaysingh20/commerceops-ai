from contextlib import contextmanager
from pathlib import Path

from langgraph.checkpoint.sqlite import SqliteSaver

from app import routing
from app.guardrails import check_input


PROJECT_ROOT = Path(__file__).resolve().parents[1]

DB_PATH = PROJECT_ROOT / "data" / "checkpoints_stage9.db"


@contextmanager
def open_graph(db_path=DB_PATH):
    db_path = Path(db_path)

    db_path.parent.mkdir(
        parents=True,
        exist_ok=True
    )

    with SqliteSaver.from_conn_string(
        str(db_path)
    ) as checkpointer:
        graph = routing.builder.compile(
            checkpointer=checkpointer
        )

        yield graph


def thread_config(thread_id: str) -> dict:

    thread_id = thread_id.strip()

    if not thread_id:
        raise ValueError("Thread ID must not be empty")

    return {
        "configurable": {
            "thread_id": thread_id
        },
        "recursion_limit": 30,
        "max_concurrency": 3
    }


def prepare_graph_input(query: str) -> dict:
    result = check_input(query)

    return {
        "query": (
            result.sanitized_text
            if result.allowed else ""
        ),
        "input_allowed": result.allowed,
        "input_reason": result.reason,
        "pii_entities": result.pii_entities,
        "matched_rules": result.matched_rules,
        "output_pii_entities": [],
        "output_reason": None
    }


def run_ticket(graph, query: str, thread_id: str):

    config = thread_config(thread_id)

    graph_input = prepare_graph_input(query)

    return graph.invoke(
        graph_input,
        config=config
    )


def stream_ticket(graph, query: str, thread_id: str):

    config = thread_config(thread_id)

    graph_input = prepare_graph_input(query)

    for event in graph.stream(
        graph_input,
        config=config,
        stream_mode="updates"
    ):
        for node_name, update in event.items():

            if node_name == "egress":
                yield {
                    "egress": {
                        "response": update["response"]
                    }
                }
            elif node_name == "classify":
                yield {
                    "classify": {
                        "category": update["category"]
                    }
                }
            else:
                yield {node_name: {}}


if __name__ == "__main__":

    thread_id = input("Enter thread ID: ").strip()

    if not thread_id:
        raise ValueError("Thread ID must not be empty")

    print("\nChoose execution mode:")
    print("1. Normal")
    print("2. Streaming")

    mode = input("\nEnter choice: ").strip()

    if mode not in ("1", "2"):
        raise ValueError("Invalid execution mode")

    with open_graph() as graph:

        print("\nCommerceOps AI")
        print("Type 'exit' to quit.\n")

        while True:

            query = input("Customer: ").strip()

            if query.lower() == "exit":
                break

            if not query:
                continue

            if mode == "1":

                result = run_ticket(
                    graph,
                    query,
                    thread_id
                )

                print("Agent:", result["response"])

            elif mode == "2":

                for event in stream_ticket(
                    graph,
                    query,
                    thread_id
                ):

                    for node_name, update in event.items():

                        print("Completed node:", node_name)

                        if not update:
                            continue

                        if node_name == "classify":
                            print("Category:", update["category"])

                        elif node_name in (
                            "finalize",
                            "escalate",
                            "unknown_handler",
                            "reject_input"
                        ):
                            print("Agent:", update["response"])

                        elif node_name == "egress":
                            print("Agent:", update["response"])
