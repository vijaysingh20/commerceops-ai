from presidio_analyzer import (
    AnalyzerEngine,
    Pattern,
    PatternRecognizer
)
from presidio_analyzer.nlp_engine import NlpEngineProvider
from presidio_analyzer.predefined_recognizers import (
    InPanRecognizer,
    InAadhaarRecognizer
)

from presidio_anonymizer import AnonymizerEngine

from presidio_anonymizer.entities import OperatorConfig


def create_analyzer():
    configuration = {
        "nlp_engine_name": "spacy",
        "models": [
            {
                "lang_code": "en",
                "model_name": "en_core_web_sm"
            }
        ]
    }

    provider = NlpEngineProvider(
        nlp_configuration=configuration
    )

    nlp_engine = provider.create_engine()

    analyzer = AnalyzerEngine(
        nlp_engine=nlp_engine,
        supported_languages=["en"]
    )

    customer_id_pattern = Pattern(
        name="customer_id_pattern",
        regex=r"\bCUS-[0-9]{6}\b",
        score=0.85
    )

    customer_id_recognizer = PatternRecognizer(
        supported_entity="CUSTOMER_ID",
        patterns=[customer_id_pattern]
    )

    analyzer.registry.add_recognizer(
        customer_id_recognizer
    )

    print("\n--- Supported entities ---")

    print(
        sorted(
            analyzer.get_supported_entities(
                language="en"
            )
        )
    )

    analyzer.registry.add_recognizer(
        InPanRecognizer()
    )

    analyzer.registry.add_recognizer(
        InAadhaarRecognizer()
    )

    return analyzer


def main():
    analyzer = create_analyzer()
    anonymizer = AnonymizerEngine()

    text = (
        "My name is Rahul Sharma. "
        "I live in Delhi. "
        "My email is rahul@example.com. "
        "My phone number is +1 202-555-0142. "
        "My customer ID is CUS-123456. "
        "Please check order ORD-1002."
    )

    results = analyzer.analyze(
        text=text,
        language="en",
        entities=[
            "PERSON",
            "LOCATION",
            "EMAIL_ADDRESS",
            "PHONE_NUMBER",
            "CUSTOMER_ID",
            "IN_PAN",
            "IN_AADHAAR"
        ],
        score_threshold=0.3
    )

    print("\n--- Detected PII ---")

    for result in results:
        print({
            "entity": result.entity_type,
            "text": text[result.start:result.end],
            "start": result.start,
            "end": result.end,
            "score": result.score
        })


    anonymized = anonymizer.anonymize(
        text=text,
        analyzer_results=results,
        operators={
            "DEFAULT": OperatorConfig("replace"),

            "EMAIL_ADDRESS": OperatorConfig(
                "replace",
                {"new_value": "[EMAIL_REMOVED]"}
            ),

            "PHONE_NUMBER": OperatorConfig(
                "redact"
            )
        }
    )

    print("\n--- Anonymized Text ---")
    print(anonymized.text)


if __name__ == "__main__":
    main()