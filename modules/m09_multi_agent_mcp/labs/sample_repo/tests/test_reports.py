from inventory.models import Order
from inventory.reports import region_summary


def test_region_summary_totals() -> None:
    summary = region_summary("EMEA", [Order("A-1", 2, 10.0), Order("B-2", 1, 30.0)])
    assert summary == {"region": "EMEA", "orders": 2, "revenue": 50.0, "aov": 25.0}
