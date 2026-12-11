import os

from dotenv import load_dotenv

from langchain_openai import ChatOpenAI
from langchain_core.messages import HumanMessage

from app.agents.shipping import build_shipping_graph
from app.agents.refund import build_refund_graph
from app.agents.product import build_product_graph
from app.agents.fraud import build_fraud_graph

from app.guardrails import check_input


AGENT_FACTORIES = {
    "shipping": build_shipping_graph,
    "refund": build_refund_graph,
    "product": build_product_graph,
    "fraud": build_fraud_graph
}


def main():
    load_dotenv()

    agent_name = input(
        "Select agent (shipping/refund/product/fraud): "
    ).strip().lower()

    if agent_name not in AGENT_FACTORIES:
        print("Invalid specialist")
        return

    query = input("Customer: ")

    checked = check_input(query)

    if not checked.allowed:
        print("Request blocked")
        return

    llm = ChatOpenAI(
        model=os.environ["OPENAI_MODEL"]
    )

    factory = AGENT_FACTORIES[agent_name]

    graph = factory(llm)

    result = graph.invoke(
        {
            "messages": [
                HumanMessage(
                    content=checked.sanitized_text
                )
            ],
            "iterations": 0,
            "seen_tool_calls": [],
            "stop_reason": None
        },
        config={"recursion_limit": 30}
    )

    print("\n--- Specialist Result ---")
    print("Agent:", agent_name)

    print("Response:", result["response"])
    print("Iterations:", result["iterations"])
    print("Stop reason:", result.get("stop_reason"))


if __name__ == "__main__":
    main()