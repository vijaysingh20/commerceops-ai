from typing import Literal

from langchain_core.tools import tool


ORDERS = {
    "ORD-1001": {
        "product": "Wireless Headphones",
        "amount": 4999,
        "currency": "INR",
        "status": "delivered",
        "payment_status": "paid"
    },
    "ORD-1002": {
        "product": "Wireless Mouse",
        "amount": 799,
        "currency": "INR",
        "status": "delayed",
        "payment_status": "paid"
    },
    "ORD-1003": {
        "product": "Smartphone",
        "amount": 12999,
        "currency": "INR",
        "status": "delivered",
        "payment_status": "paid"
    },
    "ORD-1004": {
        "product": "Mechanical Keyboard",
        "amount": 2499,
        "currency": "INR",
        "status": "cancelled",
        "payment_status": "paid"
    },
    "ORD-1005": {
        "product": "Tablet",
        "amount": 19999,
        "currency": "INR",
        "status": "processing",
        "payment_status": "under_review"
    }
}


PRODUCTS = {
    "tablet": {
        "price": 19999,
        "currency": "INR",
        "warranty_months": 36,
        "stock_quantity": 200
    },    
    "mobile": {
        "price": 29999,
        "currency": "INR",
        "warranty_months": 24,
        "stock_quantity": 100
    },
    "television": {
        "price": 16999,
        "currency": "INR",
        "warranty_months": 24,
        "stock_quantity": 300
    },
    "geyser": {
        "price": 6999,
        "currency": "INR",
        "warranty_months": 60,
        "stock_quantity": 500
    },
    "wireless mouse": {
        "price": 799,
        "currency": "INR",
        "warranty_months": 12,
        "stock_quantity": 250
    }
}


POLICIES = {
    "shipping": (
        "Delayed orders should be investigated. "
        "Customers reporting missing deliveries "
        "should be referred for delivery verification."
    ),
    "refund": (
        "Eligible products can be returned within 7 days "
        "of delivery. Refunds require human approval. "
        "Refunds above INR 2000 receive priority review."
    ),
    "product": (
        "Damaged or incorrect products should be "
        "reported for replacement or return review."
    ),
    "fraud": (
        "Unauthorized transactions must be investigated. "
        "Do not process refunds while a suspicious "
        "payment is under review."
    )
}


@tool
def get_order_details(order_id: str) -> dict:
    """Retrieve order details using an order ID,
    such as ORD-1001. Use this for order status,
    purchased products, amounts and payment status
    """

    order_id = order_id.strip().upper()

    print(f"[TOOL] get_order_details({order_id})")

    order = ORDERS.get(order_id)

    if order is None:
        return {
            "found": False,
            "order_id": order_id,
            "error": "Order not found"
        }

    return {
        "found": True,
        "order_id": order_id,
        **order
    }


@tool
def search_policy(
    topic: Literal["shipping", "refund", "product", "fraud"]
) -> dict:
    """Retrieve the official mock support policy
    for shipping, refunds, product issues or fraud.
    """

    print(f"[TOOL] search_policy({topic})")

    return {
        "topic": topic,
        "policy": POLICIES[topic]
    }


@tool
def get_product_details(product_name: str) -> dict:
    """Retrieve product details using product name,
    such as mobile. Use this for price, warranty period,
    or stock check.
    """
    print("[TOOL] get_product_details")

    product = PRODUCTS.get(product_name.strip().lower())

    if product is None:
        return {
            "found": False,
            "product_name": product_name,
            "error": "Product not found"
        }

    return {
        "found": True,
        "product_name": product_name,
        **product,
        "in_stock": product["stock_quantity"] > 0
    }


@tool
def assess_fraud_risk(order_id: str) -> dict:
    """Assess preliminary fraud risk using an order's
    payment status. Use for suspicious transactions
    and unauthorized purchase investigation.

    This tool does not confirm fraud or modify orders.
    """

    order_id = order_id.strip().upper()

    print(f"[TOOL] assess_fraud_risk({order_id})")

    order = ORDERS.get(order_id)

    if order is None:
        return {
            "found": False,
            "order_id": order_id,
            "severity": "unknown",
            "requires_review": True,
            "reason": "Order not found"
        }

    if order["payment_status"] == "under_review":
        return {
            "found": True,
            "order_id": order_id,
            "severity": "high",
            "requires_review": True,
            "reason": "Payment is currently under review"
        }

    return {
        "found": True,
        "order_id": order_id,
        "severity": "low",
        "requires_review": False,
        "reason": "No risk flag based on payment status alone"
    }

TOOLS = [
    get_order_details,
    search_policy,
    get_product_details,
    assess_fraud_risk
]

if __name__ == "__main__":
    print(get_order_details.invoke({
        "order_id": "ORD-1002"
    }))

    print(search_policy.invoke({
        "topic": "refund"
    }))

    print(get_order_details.invoke({
        "order_id": "ORD-9999"
    }))

    print(get_product_details.invoke({
        "product_name": "tablet"
    }))