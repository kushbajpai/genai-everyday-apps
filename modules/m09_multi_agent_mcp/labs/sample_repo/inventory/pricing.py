"""Pricing helpers for order analytics."""

from __future__ import annotations

from collections.abc import Sequence

from inventory.models import Order

MAX_DISCOUNT = 0.5


def order_total(order: Order) -> float:
    """Return the order total after discount, rounded to cents."""
    if not 0 <= order.discount <= MAX_DISCOUNT:
        raise ValueError(f"discount out of range: {order.discount}")
    return round(order.quantity * order.unit_price * (1 - order.discount), 2)


def revenue_by_sku(orders: Sequence[Order]) -> dict[str, float]:
    """Return total revenue per SKU."""
    revenue: dict[str, float] = {}
    for order in orders:
        revenue[order.sku] = round(revenue.get(order.sku, 0.0) + order_total(order), 2)
    return revenue


def average_order_value(orders: Sequence[Order]) -> float:
    """Return the mean order total for ``orders``."""
    totals = [order_total(order) for order in orders]
    return round(sum(totals) / len(totals), 2)
