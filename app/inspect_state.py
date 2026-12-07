
from app.persistence import open_graph, thread_config


def inspect_thread(graph, thread_id: str):

    config = thread_config(thread_id)

    snapshot = graph.get_state(config)

    checkpoint_id = snapshot.config.get(
        "configurable", {}
    ).get("checkpoint_id")

    if not checkpoint_id:
        print("No saved checkpoints found.")
        return

    print("\n--- Latest State ---")

    for field, value in snapshot.values.items():

        if field == "messages":
            print("Message count:", len(value))

        else:
            print(f"{field}: {value}")

    print("\nNext nodes:", snapshot.next)

    print("Checkpoint ID:", checkpoint_id)

    print("Metadata:", snapshot.metadata)

    print("\n--- Checkpoint History ---")

    for checkpoint in graph.get_state_history(config):

        print({
            "checkpoint_id": checkpoint.config[
                "configurable"
            ]["checkpoint_id"],

            "step": (checkpoint.metadata or {}).get("step"),

            "category": checkpoint.values.get("category"),

            "iterations": checkpoint.values.get("iterations"),

            "stop_reason": checkpoint.values.get("stop_reason"),

            "next": checkpoint.next
        })


if __name__ == "__main__":

    thread_id = input("Enter thread ID: ").strip()

    with open_graph() as graph:

        inspect_thread(graph, thread_id)
