import os

from dotenv import load_dotenv

from langchain_openai import ChatOpenAI
from langchain_core.messages import HumanMessage

from app.agents.shipping import (
    build_shipping_graph
)
from app.guardrails import check_input


def main():
    load_dotenv()

    llm = ChatOpenAI(
        model=os.environ["OPENAI_MODEL"]
    )

    graph = build_shipping_graph(llm)

    query = input("Customer:")
    checked = check_input(query)

    if not checked.allowed:
        print("Request blocked")
        return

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

    print("\n--- Shipping response ---")
    print(result["response"])

    print("\nIterations:", result["iterations"])
    print("Stop reason:", result.get("stop_reason"))


if __name__ == "__main__":
    main()