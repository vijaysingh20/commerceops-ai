from langgraph.checkpoint.sqlite import SqliteSaver

from app.routing import builder
from app.persistence import DB_PATH


thread_id = input("Enter thread ID: ").strip()

config = {
    "configurable": {
        "thread_id": thread_id
    }
}

with SqliteSaver.from_conn_string(
    str(DB_PATH)
) as checkpointer:
    graph = builder.compile(
        checkpointer=checkpointer
    )

    snapshot = graph.get_state(config)
    history = list(graph.get_state_history(config))
    history.reverse()


    for checkpoint in history:
        category = checkpoint.values.get("category")

        if category == "shipping":
            print(category, checkpoint.metadata.get("step"))
            print("\nNext:", checkpoint.next)
            print("\nCheckpoint ID:", checkpoint.config[
                "configurable"
            ]["checkpoint_id"])
            break
