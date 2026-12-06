import hashlib
import json


MAX_ITERATIONS = 4


def tool_fingerprint(tool_call: dict) -> str:
    operation = {
        "name": tool_call["name"],
        "args": tool_call["args"]
    }

    serialized = json.dumps(
        operation,
        sort_keys=True,
        separators=(",", ":")
    )

    fingerprint = hashlib.sha256(
        serialized.encode("utf-8")
    ).hexdigest()

    return fingerprint