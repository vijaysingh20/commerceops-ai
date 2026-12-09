from app.guardrails import check_output


if __name__ == "__main__":

    responses = [
        "Your order ORD-1002 is delayed.",

        "Your registered email is rahul@example.com.",

        "Your refund has been processed.",

        "I cannot verify the current shipment status.",

        ""
    ]

    for response in responses:
        result = check_output(response)

        print("\n--- Output Guardrail Result ---")

        print(result.model_dump_json(indent=2))