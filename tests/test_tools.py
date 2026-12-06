from app.tools import (
    get_order_details,
    get_product_details,
    search_policy,
    assess_fraud_risk
)


def test_valid_order():

    result = get_order_details.invoke({
        "order_id": "ORD-1002"
    })

    assert result["found"] is True
    assert result["status"] == "delayed"
    assert result["amount"] == 799


def test_invalid_order():
    result = get_order_details.invoke({
        "order_id": "ORD-0333"
    })

    assert result["found"] is False


def test_order_normalization():
    result = get_order_details.invoke({
        "order_id": "ord-1002"
    })

    assert result["found"] is True 


def test_product_lookup():
    result = get_product_details.invoke({
        "product_name": "  WIRELESS MOUSE  "
    })

    assert result["found"] is True
    assert result["price"] == 799
    assert result["stock_quantity"] == 250
    assert result["in_stock"] is True
    assert result["warranty_months"] == 12


def test_unknown_product():
    result = get_product_details.invoke({
        "product_name": "playstation"
    })

    assert result["found"] is False


def test_refund_policy():
    result = search_policy.invoke({
        "topic": "refund"
    })

    assert result["topic"] == "refund"


def test_high_fraud_risk():
    result = assess_fraud_risk.invoke({
        "order_id": "ORD-1005"
    })

    assert result["found"] is True
    assert result["severity"] == "high"
    assert result["requires_review"] is True


def test_low_fraud_risk():
    result = assess_fraud_risk.invoke({
        "order_id": "ORD-1002"
    })
    assert result["severity"] == "low"


def test_unknown_fraud_risk():
    result = assess_fraud_risk.invoke({
        "order_id": "ORD-9999"
    })
    assert result["severity"] == "unknown"