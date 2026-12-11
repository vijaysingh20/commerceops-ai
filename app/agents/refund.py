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
def get_refund_policy() -> dict:
    """Retrieve the company's refund policy"""

    return search_policy.invoke({
        "topic": "refund"
    })

REFUND_PROMPT = """
You are the refund specialist for CommerceOps AI.

Responsibilities:
- Investigate refund and return requests.
- Retrieve order and payment information.
- Explain refund policies and review requirements.
- Assess preliminary payment risk when relevant.

Use get_order_details for order information.
Use get_refund_policy for refund eligibility rules.
Use assess_fraud_risk for payment-risk investigation.

Refunds require human approval.
Refunds above INR 2000 receive priority review.
Do not recommend processing a refund while a
suspicious payment is under review.

Do not confirm eligibility if required information,
such as the delivery date, is unavailable.

You cannot execute or approve refunds.
"""

REFUND_CONFIG = SpecialistConfig(
    name="refund",
    prompt=REFUND_PROMPT,
    tools=(
        get_order_details,
        get_refund_policy,
        assess_fraud_risk
    )
)


def build_refund_graph(llm):
    return build_specialist_graph(
        llm,
        REFUND_CONFIG
    )