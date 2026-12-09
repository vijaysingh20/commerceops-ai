from app.persistence import (
    open_graph,
    thread_config
)


if __name__ == "__main__":
    
    with open_graph() as graph:
        config = thread_config("staged6-ingress-A")

        history = list(
            graph.get_state_history(config)
        )

        leaked_checkpoints = 0

        for checkpoint in history:
            if "rahul@example.com" in repr(
                checkpoint.values
            ): 
                leaked_checkpoints += 1

        print("Checkpoints inspected:", len(history))

        print("PII leaks found:", leaked_checkpoints)

        assert history
        assert leaked_checkpoints == 0