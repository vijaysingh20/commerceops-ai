import os
from time import perf_counter
from dotenv import load_dotenv

from langchain_core.callbacks import (
    BaseCallbackHandler
)
from langchain_openai import ChatOpenAI

from app.guardrails import check_input
from app.supervisor import (
    build_supervisor_graph
)


class RunTrace(BaseCallbackHandler):

    def __init__(self):
        self.model_calls = 0
        self.tools = []


    def on_chat_model_start(
        self,
        serialized,
        message,
        **kwargs
    ):
        self.model_calls += 1


    def on_tool_start(
        self,
        serialized,
        input_str,
        **kwargs
    ):
        tool_name = (
            serialized or {}
        ).get(
            "name",
            "unknown"
        )

        self.tools.append(tool_name)


def main():

    load_dotenv()

    query = input(
        "Customer: "
    ).strip()

    checked = check_input(query)

    if not checked.allowed:
        print("Request blocked:", checked.reason)
        
        return

    llm = ChatOpenAI(
        model=os.environ["OPENAI_MODEL"]
    )

    graph = build_supervisor_graph(
        llm
    )

    trace = RunTrace()

    started = perf_counter()

    result = graph.invoke(
        {
            "query": checked.sanitized_text,
            "findings": [],
            "delegations": 0,
            "stop_reason": None
        },
        config={
            "recursion_limit": 30,
            "callbacks": [trace]
        }
    )

    elapsed = perf_counter() - started

    print("\n" + "=" * 50)
    print("INVESTIGATION RESULTS")
    print("=" * 50)

    for index, finding in enumerate(
        result["findings"],
        start=1
    ):

        print(f"\nFinding {index}")

        print(
            "Worker:",
            finding["worker"]
        )

        print(
            "Task:",
            finding["task"]
        )

        print(
            "Observation:",
            finding["observation"]
        )

        print(
            "Status:",
            finding["status"]
        )

        print(
            "Iterations:",
            finding["iterations"]
        )

        print(
            "Stop reason:",
            finding["stop_reason"]
        )

    print("\n" + "=" * 50)
    print("EXECUTION METRICS")
    print("=" * 50)

    print(
        "Delegations:",
        result["delegations"]
    )

    print(
        "Model invocations:",
        trace.model_calls
    )

    print(
        "Tool executions started:",
        len(trace.tools)
    )

    print(
        "Tools:",
        trace.tools
    )

    print(
        "Supervisor stop reason:",
        result.get("stop_reason")
    )

    print(
        f"Execution time: {elapsed:.2f} seconds"
    )

    print("\n" + "=" * 50)
    print("CUSTOMER RESPONSE")
    print("=" * 50)

    print(result["response"])


if __name__ == "__main__":

    main()