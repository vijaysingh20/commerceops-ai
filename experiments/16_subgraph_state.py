from typing import TypedDict, NotRequired

from langgraph.graph import StateGraph, START, END


class ParentState(TypedDict):
    query: str
    category: str
    response: NotRequired[str]


class ShippingState(TypedDict):
    order_id: str
    shipment_status: NotRequired[str]
    finding: NotRequired[str]


def lookup_order(state: ShippingState) -> dict:
    print("[SHIPPING] Looking up order")

    return {
        "shipment_status": "delayed"
    }


def prepare_finding(state: ShippingState) -> dict:
    print("[SHIPPING] Preparing finding")

    return {
        "finding": (
            f"Order {state['order_id']} "
            f"is {state["shipment_status"]}"
        )
    }


def shipping_handler(state: ParentState) -> dict:
    print("[PARENT] Calling shipping subgraph")

    child_input = {
        "order_id": state["query"]
    }

    child_result = shipping_graph.invoke(
        child_input
    )

    print("[CHILD RESULT]", child_result)

    return {
        "response": child_result["finding"]
    }


shipping_builder = StateGraph(ShippingState)

shipping_builder.add_node("lookup", lookup_order)
shipping_builder.add_node("finding", prepare_finding)

shipping_builder.add_edge(START, "lookup")
shipping_builder.add_edge("lookup", "finding")
shipping_builder.add_edge("finding", END)

shipping_graph = shipping_builder.compile()


parent_builder = StateGraph(ParentState)

parent_builder.add_node("shipping", shipping_handler)

parent_builder.add_edge(START, "shipping")
parent_builder.add_edge("shipping", END)

parent_graph = parent_builder.compile()


if __name__ == "__main__":
    result = parent_graph.invoke({
        "query": "ORD-1002",
        "category": "shipping"
    })

    print("\n--- Parent Result ---")
    print(result)