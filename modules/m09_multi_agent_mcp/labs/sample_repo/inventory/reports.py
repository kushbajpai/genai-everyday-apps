"""Dashboard report builders."""

from __future__ import annotations

from collections.abc import Sequence
from typing import Any

from inventory.models import Order
from inventory.pricing import average_order_value, order_total


def region_summary(region: str, orders: Sequence[Order]) -> dict[str, Any]:
    """Summarise one region's orders for the dashboard tile."""
    revenue = round(sum(order_total(order) for order in orders), 2)
    return {
        "region": region,
        "orders": len(orders),
        "revenue": revenue,
        "aov": average_order_value(orders),
    }
