"""Domain models."""

from __future__ import annotations

from dataclasses import dataclass


@dataclass(frozen=True)
class Order:
    """A single order line as stored by the order service."""

    sku: str
    quantity: int
    unit_price: float
    discount: float = 0.0
