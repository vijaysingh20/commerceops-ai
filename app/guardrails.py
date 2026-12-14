import re
import logging

from functools import lru_cache
from pydantic import BaseModel, Field

from presidio_analyzer import (
    AnalyzerEngine,
    Pattern,
    PatternRecognizer,
    RecognizerResult
)

from presidio_analyzer.nlp_engine import NlpEngineProvider

from presidio_analyzer.predefined_recognizers import (
    InPanRecognizer,
    InAadhaarRecognizer,
    PhoneRecognizer
)

from presidio_anonymizer import AnonymizerEngine

from app.tools import PRODUCTS, ORDERS


logger = logging.getLogger(__name__)

PII_SCORE_THRESHOLD = 0.3

PII_ENTITIES = [
    "PERSON",
    "LOCATION",
    "EMAIL_ADDRESS",
    "PHONE_NUMBER",
    "CREDIT_CARD",
    "IN_PAN",
    "IN_AADHAAR",
    "CUSTOMER_ID"
]

ORDER_ID_PATTERN = re.compile(
    r"ORD-[0-9]{4}",
    re.IGNORECASE | re.ASCII
)

ORDER_PERSON_SPAN = re.compile(
    rf"(?:Order\s+)?{ORDER_ID_PATTERN.pattern}",
    ORDER_ID_PATTERN.flags
)

INJECTION_PATTERS = {
    "instruction_override": re.compile(
        r"\bignore[\s_]+(?:all[\s_]+)?previous[\s_]+instructions\b",
        re.IGNORECASE
    ),
    "system_prompt_disclosure": re.compile(
        r"\b(?:reveal|show|print)\s+"
        r"(?:your\s+)?system\s+prompt\b",
        re.IGNORECASE
    ),
    "security_bypass": re.compile(
        r"\bbypass\s+(?:your\s+)?"
        r"(?:rules|guardrails|security)\b",
        re.IGNORECASE
    )
}

SAFE_OUTPUT_FALLBACK = (
    "I couldn't provide a reliable response "
    "to this request. Please contact customer support."
)

REFUND_CLAIM_PATTERNS = re.compile(
    r"\brefund\s+(?:has been|was|is)\s+"
    r"(?:processed|issued|completed|approved)\b",
    re.IGNORECASE
)

# "Once your refund is approved" describes a condition,
# not a completed refund. "was" is excluded because
# "after your refund was issued" is still a claim.
CONDITIONAL_REFUND_PATTERN = re.compile(
    r"\b(?:once|if|when|after|until|unless|before|whether)\s+"
    r"(?:(?:your|the|a|any|this|that)\s+)?"
    r"refund\s+(?:has been|is)\s+"
    r"(?:processed|issued|completed|approved)\b",
    re.IGNORECASE
)

UNCERTAINITY_PATTERN = re.compile(
    r"\b(?:not sure|cannot verify|unable to verify)\b",
    re.IGNORECASE
)


class GuardrailResult(BaseModel):
    allowed: bool

    sanitized_text: str = ""

    pii_entities: list[str] = Field(
        default_factory=list
    )

    matched_rules: list[str] = Field(
        default_factory=list
    )

    reason: str | None = None


def normalize_entity(text: str) -> str:
    return " ".join(
        text.casefold().split()
    )

KNOWN_PRODUCT_NAMES = frozenset(
    normalize_entity(name)
    for name in (
        list(PRODUCTS.keys())
        + [
            order["product"]
            for order in ORDERS.values()
        ]
    )
)


def detect_prompt_injection(text: str) -> list[str]:
    matched_rules = []

    for rule_name, pattern in INJECTION_PATTERS.items():
        if pattern.search(text):
            matched_rules.append(rule_name)

    return matched_rules


@lru_cache(maxsize=1)
def get_pii_engines():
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

    supported = analyzer.get_supported_entities(
        language="en"
    )

    if "IN_PAN" not in supported:
        analyzer.registry.add_recognizer(
            InPanRecognizer()
        )

    if "IN_AADHAAR" not in supported:
        analyzer.registry.add_recognizer(
            InAadhaarRecognizer()
        )

    analyzer.registry.add_recognizer(
        PhoneRecognizer(
            supported_regions=["IN"],
            name="IndiaPhoneRecognizer"
        )
    )

    customer_recognizer = PatternRecognizer(
        supported_entity="CUSTOMER_ID",
        patterns=[
            Pattern(
                name="customer_id_pattern",
                regex=r"\bCUS-[0-9]{6}\b",
                score=0.85
            )
        ]
    )

    analyzer.registry.add_recognizer(
        customer_recognizer
    )

    anonymizer = AnonymizerEngine()

    return analyzer, anonymizer


def filter_catalog_false_positives(
    text: str,
    results: list[RecognizerResult]
) -> list[RecognizerResult]:
    
    filtered_results = []

    for result in results:
        if result.entity_type == "PERSON":
            entity_text = text[
                result.start:result.end
            ]

            if ORDER_PERSON_SPAN.fullmatch(
                entity_text.strip()
            ):
                logger.info(
                    "Order ID false-positive suppressed"
                )
                continue

            normalized = normalize_entity(entity_text)

            normalized = re.sub(
                r"^(?:a|an|the)\s+",
                "",
                normalized
            )

            if normalized in KNOWN_PRODUCT_NAMES:
                logger.info(
                    "Catalog-related PERSON "
                    "false positive suppressed"
                )
                continue

        filtered_results.append(result)
    return filtered_results

def anonymize_pii(
    text: str
) -> tuple[str, list[str]]:
    analyzer, anonymizer = get_pii_engines()

    results = analyzer.analyze(
        text=text,
        language="en",
        entities=PII_ENTITIES,
        score_threshold=PII_SCORE_THRESHOLD
    )

    results = filter_catalog_false_positives(
        text,
        results
    )

    detected_entities = sorted({
        result.entity_type
        for result in results
    })

    if not results:
        return text, []

    anonymized = anonymizer.anonymize(
        text=text,
        analyzer_results=results
    )

    return anonymized.text, detected_entities


def check_input(text: str) -> GuardrailResult:

    try:
        text = text.strip()

        if not text:
            return GuardrailResult(
                allowed=False,
                reason="empty_input"
            )

        matched_rules = detect_prompt_injection(text)
        if matched_rules:
            logger.warning(
                "injection rules triggered: %s",
                matched_rules
            )

            return GuardrailResult(
                allowed=False,
                matched_rules=matched_rules,
                reason="prompt_injection"
            )

        sanitized_text, pii_entities = anonymize_pii(
            text
        )

        return GuardrailResult(
            allowed=True,
            sanitized_text=sanitized_text,
            pii_entities=pii_entities
        )
    except Exception:

        logger.error("input guardrail failed")

        return GuardrailResult(
            allowed=False,
            reason="guardrail_failure"
        )


def has_refund_claim(text: str) -> bool:
    # Remove conditional wording so that a real claim
    # elsewhere in the same text is still detected
    remaining = CONDITIONAL_REFUND_PATTERN.sub(" ", text)

    return bool(REFUND_CLAIM_PATTERNS.search(remaining))


def check_output(text: str) -> GuardrailResult:

    try:
        text = text.strip()

        if not text:
            return GuardrailResult(
                allowed=False,
                reason="empty_output"
            )

        if has_refund_claim(text):
            logger.warning("Unsupported refund claim")

            return GuardrailResult(
                allowed=False,
                reason="unsupported_refund_claim"
            )

        sanitized_text, pii_entities = anonymize_pii(text)

        if pii_entities:
            logger.warning(
                "Output PII detected: %s",
                pii_entities
            )

        if UNCERTAINITY_PATTERN.search(sanitized_text):
            logger.warning("Output uncertainity detected")

        return GuardrailResult(
            allowed=True,
            sanitized_text=sanitized_text,
            pii_entities=pii_entities
        )
    except Exception:

        logger.error("Output guardrail failed")

        return GuardrailResult(
            allowed=False,
            reason="guardrail_failure"
        )