from app.safety import tool_fingerprint


def test_same_operation_different_ids():
    call_1 = {
        "name": "get_order_details",
        "args": {"order_id": "ORD-1002"},
        "id": "call_001"
    }

    call_2 = {
        "name": "get_order_details",
        "args": {"order_id": "ORD-1002"},
        "id": "call_002"
    }

    assert tool_fingerprint(call_1) == tool_fingerprint(call_2)


def test_different_arguments():
    call_1 = {
        "name": "get_order_details",
        "args": {"order_id": "ORD-1002"}
    }

    call_2 = {
        "name": "get_order_details",
        "args": {"order_id": "ORD-1003"}
    }

    assert tool_fingerprint(call_1) != tool_fingerprint(call_2)



def test_argument_key_order():
    call_1 = {
        "name": "example_tool",
        "args": {"a": 10, "b": 20}
    }

    call_2 = {
        "name": "example_tool",
        "args": {"b": 20, "a": 10}
    }

    assert tool_fingerprint(call_1) == tool_fingerprint(call_2)


def test_different_tool_names():
    call_1 = {
        "name": "tool_a",
        "args": {"value": 10}
    }

    call_2 = {
        "name": "tool_b",
        "args": {"value": 10}
    }

    assert tool_fingerprint(call_1) != tool_fingerprint(call_2)