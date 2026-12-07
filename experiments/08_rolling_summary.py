import os

from typing import NotRequired

from dotenv import load_dotenv
from langchain_openai import ChatOpenAI

from langchain_core.messages import (
    HumanMessage,
    AIMessage
)

from langgraph.graph import (
    MessagesState,
    StateGraph,
    START,
    END
)

from langgraph.checkpoint.memory import InMemorySaver

from app.context import build_summary_update


class SummaryState(MessagesState):
    summary: NotRequired[str]


if __name__ == "__main__":
    load_dotenv()

    llm = ChatOpenAI(
        model=os.environ["OPENAI_MODEL"]
    )

    def summarize_node(state: SummaryState) -> dict:
        return build_summary_update(
            messages=state["messages"],
            previous_summary=state.get("summary", ""),
            summarizer=llm
        )

    builder = StateGraph(SummaryState)

    builder.add_node("summarize", summarize_node)

    builder.add_edge(START, "summarize")
    builder.add_edge("summarize", END)

    graph = builder.compile(
        checkpointer=InMemorySaver()
    )

    config = {
        "configurable": {
            "thread_id": "summary-demo"
        }
    }

    result = graph.invoke({
        "messages": [
            HumanMessage(
                content="Where is ORD-1002?"
            ),
            AIMessage(
                content="Your wireless Mouse order is delayed."
            ),
            HumanMessage(
                content="How much did I pay?"
            ),
            AIMessage(
                content="You paid INR 799."
            ),
            HumanMessage(
                content="What is the warranty?"
            )
        ]
    }, config)

    print("\n--- First summarization ---")

    print("Summary:", result.get("summary"))
    print("Remaining messages:", len(result["messages"]))

    for message in result["messages"]:
        print(type(message).__name__, message.content)

    result = graph.invoke({
        "messages": [
            AIMessage(
                content="The warranty is 12 months."
            ),
            HumanMessage(
                content="Can I return it?"
            )
        ]
    }, config)

    print("\n--- Second summarization ---")

    print("Summary:", result.get("summary"))
    print("Remaining messages:", len(result["messages"]))

    for message in result["messages"]:
        print(type(message).__name__, message.content)


    result = graph.invoke({
        "messages": [
            AIMessage(
                content="Refunds require human approval."
            ),
            HumanMessage(
                content="Which order are we discussing?"
            )
        ]
    }, config)

    print("\n--- Third summarization ---")

    print("Summary:", result.get("summary"))
    print("Remaining messages:", len(result["messages"]))

    for message in result["messages"]:
        print(type(message).__name__, message.content)