from langchain_core.tools import tool

from app.tools import(
    get_order_details,
    get_product_details,
    search_policy
)
from app.agents.base import (
    SpecialistConfig,
    build_specialist_graph
)


@tool
def get_product_policy() -> dict:
    """Retrieve the company's product support policy."""

    return search_policy.invoke({
        "topic": "product"
    })


PRODUCT_PROMPT = """
You are the product specialist for CommerceOps AI.

Responsibilities:
- Answer product-information questions.
- Retrieve prices, warranty and stock information.
- Investigate damaged or incorrect products.
- Explain replacement and return-review policies.

Use get_product_details for catalog information.
Use get_order_details to identify purchased products.
Use get_product_policy for product support policies.

Distinguish current catalog prices from the amount
a customer originally paid for an order.

Never invent warranty periods or stock quantities.
Do not claim to create replacements or modify orders.
"""

PRODUCT_CONFIG = SpecialistConfig(
    name="product",
    prompt=PRODUCT_PROMPT,
    tools=(
        get_product_details,
        get_product_policy,
        get_order_details
    )
)


def build_product_graph(llm):
    
    return build_specialist_graph(
        llm,
        PRODUCT_CONFIG
    )