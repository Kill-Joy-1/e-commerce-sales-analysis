import sys
from pathlib import Path

import numpy as np
import pandas as pd

sys.path.append(str(Path(__file__).resolve().parent.parent))

from analysis import clean_orders, kpis  # noqa: E402


def row(**overrides):
    base = {
        "order_id": "O1", "order_date": "2025-01-05", "customer_id": "C1",
        "city": "Pune", "category": "Beauty", "product": "Face Wash",
        "list_price": 1000, "cost_per_unit": 600, "quantity": 2,
        "discount": 0.0, "payment_method": "UPI", "delivery_type": "Standard",
        "rating": 4.0, "status": "Delivered",
    }
    base.update(overrides)
    return base


def test_duplicates_and_invalid_rows_are_removed():
    raw = pd.DataFrame([
        row(),                                   # kept
        row(),                                   # exact duplicate -> removed
        row(order_id="O2", order_date="bad"),    # invalid date -> removed
        row(order_id="O3", quantity=0),          # invalid quantity -> removed
        row(order_id="O4", order_date="2025-01-06", status="Cancelled"),  # kept
    ])
    clean, log = clean_orders(raw)
    assert set(clean["order_id"]) == {"O1", "O4"}
    assert log["exact_duplicates_removed"] == 1
    assert log["invalid_dates_dropped"] == 1
    assert log["invalid_quantity_or_price_dropped"] == 1


def test_profit_is_net_revenue_minus_cogs():
    # 2 x 1000 at 50% off = 1000 net revenue; COGS = 2 x 600 = 1200; profit = -200
    clean, _ = clean_orders(pd.DataFrame([row(discount=0.5)]))
    assert clean.loc[0, "net_revenue"] == 1000
    assert clean.loc[0, "gross_profit"] == -200
    assert clean.loc[0, "discount_band"] == "50%+"


def test_returned_and_cancelled_orders_have_zero_revenue_and_profit():
    raw = pd.DataFrame([
        row(order_id="O5", status="Returned"),
        row(order_id="O6", status="Cancelled"),
    ])
    clean, _ = clean_orders(raw)
    assert (clean["realized_revenue"] == 0).all()
    assert (clean["gross_profit"] == 0).all()


def test_missing_city_becomes_unknown():
    clean, _ = clean_orders(pd.DataFrame([row(city=None)]))
    assert clean.loc[0, "city"] == "Unknown"


def test_aov_uses_delivered_orders_only():
    raw = pd.DataFrame([
        row(order_id="O1", list_price=600, cost_per_unit=300, quantity=1),  # 600 delivered
        row(order_id="O2", list_price=900, cost_per_unit=300, quantity=1,
            status="Cancelled"),                                             # not counted
    ])
    clean, _ = clean_orders(raw)
    k = kpis(clean)
    assert k["delivered_orders"] == 1
    assert k["average_order_value_inr"] == 600.0
    assert k["cancellation_rate_pct"] == 50.0
