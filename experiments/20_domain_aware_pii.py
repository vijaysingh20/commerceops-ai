from app.guardrails import (
    get_pii_engines,
    PII_ENTITIES,
    PII_SCORE_THRESHOLD,
    check_input
)


queries = [
    "Is the Wireless Mouse in stock?",

    "I purchased a Wireless Mouse.",

    "What is the warranty of a Tablet?",

    "Is the Mechanical Keyboard available?",

    "My name is Rahul Sharma.",

    "My email is rahul@example.com. "
    "Is the Wireless Mouse in stock?",

    "My customer ID is CUS-123456. "
    "Check ORD-1002.",

    "Your order ORD-1002 is for a Wireless Mouse.",

    "Your order ORD-1002 is for a Wireless Mouse. "
    "It was paid for (INR 799) and is currently "
    "marked as delayed.",

    "Rahul Sharma purchased order ORD-1002.",

    "Where is ORD-9999?"
]

if __name__ == "__main__":
    analyzer, _ = get_pii_engines()

    for query in queries:
        print("\n--- Original ---")
        print(query)

        results = analyzer.analyze(
            text=query,
            language="en",
            entities=PII_ENTITIES,
            score_threshold=PII_SCORE_THRESHOLD
        )

        print("Row detections:")

        for result in results:
            print(
                result.entity_type,
                query[result.start:result.end],
                result.score
            )

        checked = check_input(query)

        print("Sanitized:", checked.sanitized_text)
        print("Remaining PII:", checked.pii_entities)