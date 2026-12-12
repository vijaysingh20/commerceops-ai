from unittest.mock import Mock

from app.supervisor import (
    make_worker_node,
    synthesize_node,
    build_supervisor_graph,
    make_supervisor_agent,
    SupervisorDecision
)


def test_worker_wrapper_success():

    specialist = Mock()

    specialist.invoke.return_value = {
        "response": "Order ORD-1002 is delayed.",
        "iterations": 2,
        "stop_reason": None,
        "output_reason": None
    }

    worker = make_worker_node(
        "shipping",
        specialist
    )

    state = {
        "query": "Where is ORD-1002?",
        "task": "Retrieve order status.",
        "findings": [],
        "delegations": 1
    }

    update = worker(state)

    finding = update["findings"][0]

    assert finding["worker"] == "shipping"
    assert finding["status"] == "reported"
    assert finding["iterations"] == 2
    assert finding["stop_reason"] is None

    assert finding["observation"] == (
        "Order ORD-1002 is delayed."
    )

    # Verify isolated worker input
    worker_input = (
        specialist.invoke.call_args.args[0]
    )

    assert worker_input["iterations"] == 0
    assert worker_input["seen_tool_calls"] == []
    assert worker_input["stop_reason"] is None

    assert len(worker_input["messages"]) == 1

    assert "delegations" not in worker_input
    assert set(update) == {"findings"}

    specialist.invoke.assert_called_once()


def test_circuit_breaker():
    specialist = Mock()

    specialist.invoke.return_value = {
        "response": "Please contact customer support.",
        "iterations": 4,
        "stop_reason": "max_iterations",
        "output_reason": None
    }

    worker = make_worker_node(
        "shipping",
        specialist
    )

    state = {
        "query": "Where is ORD-1002?",
        "task": "Retrieve order status.",
        "findings": [],
        "delegations": 1
    }

    update = worker(state)

    finding = update["findings"][0]

    assert finding["status"] == "incomplete"
    assert finding["stop_reason"] == "max_iterations"
    assert finding["iterations"] == 4
    assert len(update["findings"]) == 1


def test_worker_failure():
    specialist = Mock()

    specialist.invoke.side_effect = TimeoutError(
        "Internal model request timed out"
    )

    worker = make_worker_node(
        "shipping",
        specialist
    )

    state = {
        "query": "Where is ORD-1002?",
        "task": "Retrieve order status.",
        "findings": [],
        "delegations": 1
    }

    update = worker(state)

    finding = update["findings"][0]

    assert finding["status"] == "failed"
    assert finding["stop_reason"] == "worker_execution_failure"
    assert finding["iterations"] is None
    assert (
        "Internal model request timed out"
        not in repr(update)
    )

    assert len(update["findings"]) == 1

    specialist.invoke.assert_called_once()


def test_partial_failure_synthesis():

    state = {
        "query": (
            "Where is my order and "
            "can I get a refund?"
        ),
        "delegations": 2,
        "stop_reason": None,
        "findings": [
            {
                "worker": "shipping",
                "task": "Check order status.",
                "observation": "Order ORD-1002 is delayed.",
                "status": "reported",
                "iterations": 2,
                "stop_reason": None
            },
            {
                "worker": "refund",
                "task": "Check refund eligibility.",
                "observation": "Internal timeout error.",
                "status": "failed",
                "iterations": None,
                "stop_reason": "worker_execution_failure"
            }
        ]
    }

    result = synthesize_node(state)

    response = result["response"]

    assert "ORD-1002" in response
    assert "delayed" in response
    assert "refund check" in response
    assert "Internal timeout error" not in response


def test_duplicate_observations():
    
    state = {
        "query": (
            "Where is my order and "
            "can I get a refund?"
        ),
        "delegations": 3,
        "stop_reason": None,
        "findings": [
            {
                "worker": "shipping",
                "task": "Check order status.",
                "observation": "Order is delayed.",
                "status": "reported",
                "iterations": 2,
                "stop_reason": None
            },
            {
                "worker": "refund",
                "task": "Check order status.",
                "observation": "Order is delayed.",
                "status": "reported",
                "iterations": 2,
                "stop_reason": None
            },
            {
                "worker": "refund",
                "task": "Check refund eligibility.",
                "observation": "Internal timeout error.",
                "status": "failed",
                "iterations": None,
                "stop_reason": "worker_execution_failure"
            }
        ]
    }

    result = synthesize_node(state)

    response = result["response"]

    assert response.count("Order is delayed.") == 1


def test_supervisor_failure_synthesis():
    
    state = {
        "query": (
            "Where is my order and "
            "can I get a refund?"
        ),
        "delegations": 1,
        "stop_reason": "supervisor_failure",
        "findings": [
            {
                "worker": "shipping",
                "task": "Check order status.",
                "observation": (
                    "Order ORD-1002 is delayed."
                ),
                "status": "reported",
                "iterations": 2,
                "stop_reason": None
            }
        ]
    }

    result = synthesize_node(state)

    response = result["response"]

    assert "Order ORD-1002 is delayed." in response

    assert (
        "I couldn't finish reviewing the full request."
        in response
    )

    assert "supervisor_failure" not in response


def test_empty_findings():
    state = {
        "query": "Tell me a joke.",
        "delegations": 0,
        "findings": [],
        "stop_reason": None
    }

    result = synthesize_node(state)

    response = result["response"]

    assert response == (
        "Please provide more details "
        "about your e-commerce request."
    )


def test_supervisor_graph_construction():

    fake_model = Mock()

    graph = build_supervisor_graph(
        fake_model
    )

    assert graph is not None

    fake_model.with_structured_output.assert_called_once_with(
        SupervisorDecision
    )

    assert fake_model.bind_tools.call_count == 4

    fake_model.invoke.assert_not_called()

    fake_model.with_structured_output.return_value.invoke.assert_not_called()

    fake_model.bind_tools.return_value.invoke.assert_not_called()


def test_supervisor_all_workers_attempted():

    fake_supervisor = Mock()

    fake_supervisor.invoke.return_value = (
        SupervisorDecision(
            next_worker="FINISH",
            task=""
        )
    )

    supervisor = make_supervisor_agent(
        fake_supervisor
    )

    findings = [
        {
            "worker": worker,
            "task": "Investigate request.",
            "observation": "Investigation complete.",
            "status": "reported",
            "iterations": 2,
            "stop_reason": None
        }
        for worker in (
            "shipping",
            "refund",
            "product",
            "fraud"
        )
    ]

    state = {
        "query": "Investigate my order.",
        "findings": findings,
        "delegations": 4,
        "stop_reason": None
    }

    result = supervisor(state)

    assert result["next_worker"] == "FINISH"

    fake_supervisor.invoke.assert_called_once()