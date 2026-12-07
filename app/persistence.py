from contextlib import contextmanager
from pathlib import Path

from langgraph.checkpoint.sqlite import SqliteSaver

from app.routing import builder


PROJECT_ROOT = Path(__file__).resolve().parents[1]

DB_PATH = PROJECT_ROOT / "data" / "checkpoints.db"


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
        graph = builder.compile(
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
        "recursion_limit": 30
    }


def run_ticket(graph, query: str, thread_id: str):

    config = thread_config(thread_id)

    return graph.invoke(
        {"query": query},
        config=config
    )


def stream_ticket(graph, query: str, thread_id: str):

    config = thread_config(thread_id)

    yield from graph.stream(
        {"query": query},
        config=config,
        stream_mode="updates"
    )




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
                            "unknown_handler"
                        ):
                            print("Agent:", update["response"])
