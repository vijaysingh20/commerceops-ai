from langchain_core.tools import tool

from app.tools import (
    get_order_details,
    search_policy
)
from app.agents.base import (
    SpecialistConfig,
    build_specialist_graph
)


@tool
def get_shipping_policy() -> dict:
    """Retrieve company's shipping policy"""

    return search_policy.invoke({
        "topic": "shipping"
    })


SHIPPING_PROMPT = """
You are the shipping specialist for CommerceOps AI.

Responsibilities:
- Investigate delivery delays and missing orders.
- Retrieve order and shipment information.
- Answer shipping-policy questions.

Use get_order_details for order-specific questions.
Use get_shipping_policy for shipping policies.

Ask for an order ID when required and unavailable.
Never invent carrier information or delivery dates.
"""

SHIPPING_CONFIG = SpecialistConfig(
    name="shipping",
    prompt=SHIPPING_PROMPT,
    tools=(
        get_order_details,
        get_shipping_policy
    )
)


def build_shipping_graph(llm):
    return build_specialist_graph(
        llm,
        SHIPPING_CONFIG
    )