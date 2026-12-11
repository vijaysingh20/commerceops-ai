from app.routing import graph


if __name__ == "__main__":

    print(
        graph.get_graph(
            xray=True
        ).draw_mermaid()
    )