import os

from dotenv import load_dotenv
from langchain_openai import ChatOpenAI
from langchain_core.messages import (
    SystemMessage,
    HumanMessage
)

from app.tools import TOOLS


load_dotenv()

llm = ChatOpenAI(
    model=os.environ["OPENAI_MODEL"]
)

llm_with_tools = llm.bind_tools(TOOLS)


messages = [
    SystemMessage(
        content=(
            "You are an ecommerce support assistant. "
            "Use tools for order-specific information. "
            "Do not invent order details."
        )
    ),
    HumanMessage(
        content="What is the status of order ORD-1002?"
    )
]

response = llm_with_tools.invoke(messages)


if __name__ == "__main__":
    print("\nAI response content:")
    print(response.content)

    print("\nRequested tool calls:")
    print(response.tool_calls)

    messages.append(response)

    tools_by_name = {
        t.name: t for t in TOOLS
    }

    for tool_call in response.tool_calls:
        tool_name = tool_call["name"]

        selected_tool = tools_by_name[tool_name]

        tool_result = selected_tool.invoke(tool_call)

        print("\nTool result:")
        print(tool_result)

        messages.append(tool_result)

    final_response = llm.invoke(messages)

    print("\nFinal answer:")
    print(final_response.content)