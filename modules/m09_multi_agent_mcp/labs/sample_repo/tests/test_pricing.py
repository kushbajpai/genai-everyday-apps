import pytest

from inventory.models import Order
from inventory.pricing import average_order_value, order_total, revenue_by_sku


def test_order_total_applies_discount() -> None:
    assert order_total(Order("A-1", 2, 50.0, 0.1)) == 90.0


def test_order_total_rejects_bad_discount() -> None:
    with pytest.raises(ValueError):
        order_total(Order("A-1", 1, 10.0, 0.9))


def test_revenue_by_sku_groups_orders() -> None:
    orders = [Order("A-1", 1, 10.0), Order("A-1", 2, 10.0), Order("B-2", 1, 5.0)]
    assert revenue_by_sku(orders) == {"A-1": 30.0, "B-2": 5.0}


def test_average_order_value_two_orders() -> None:
    orders = [Order("A-1", 1, 10.0), Order("B-2", 3, 10.0)]
    assert average_order_value(orders) == 20.0
