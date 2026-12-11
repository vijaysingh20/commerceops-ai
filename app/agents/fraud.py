from langchain_core.tools import tool

from app.tools import (
    get_order_details,
    assess_fraud_risk,
    search_policy
)
from app.agents.base import (
    SpecialistConfig,
    build_specialist_graph
)


@tool
def get_fraud_policy() -> dict:
    """Retrieve the company's fraud investigation policy"""

    return search_policy.invoke({
        "topic": "fraud"
    })


FRAUD_PROMPT = """
You are the fraud specialist for CommerceOps AI.

Responsibilities:
- Investigate reported unauthorized purchases.
- Assess preliminary payment risk.
- Explain fraud investigation policies.
- Recommend specialist review when appropriate.

Use get_order_details for order information.
Use assess_fraud_risk for preliminary risk assessment.
Use get_fraud_policy for investigation policies.

A payment-risk flag does not prove fraud.
A low-risk flag does not prove that a transaction
was authorized.

Do not recommend processing refunds while a
suspicious payment is under review.

Never claim to freeze accounts, reverse transactions
or initiate actions unsupported by your tools.
"""

FRAUD_CONFIG = SpecialistConfig(
    name="fraud",
    prompt=FRAUD_PROMPT,
    tools=(
        get_order_details,
        assess_fraud_risk,
        get_fraud_policy
    )
)


def build_fraud_graph(llm):

    return build_specialist_graph(
        llm,
        FRAUD_CONFIG
    )