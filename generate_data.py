"""Generate a synthetic Indian e-commerce orders dataset (amounts in INR).

10,000 orders across 7 categories, 14 cities, 6 payment methods and 3 delivery
types. Each product has a list price and a unit cost, so profit can be
computed. Replace this with a real export when you have one.

The output deliberately contains messy rows (duplicates, missing values,
invalid quantities and dates) so the cleaning step has real work to do.
"""
from pathlib import Path

import numpy as np
import pandas as pd

RAW_PATH = Path(__file__).parent / "data" / "raw" / "orders_raw.csv"
N_ORDERS = 10_000
N_CUSTOMERS = 4_000
SEED = 42

# (category, product, list_price_inr, cost_ratio, sampling_weight)
# cost_per_unit = list_price * cost_ratio
PRODUCTS = [
    ("Electronics", "Smartphone", 16999, 0.78, 0.10),
    ("Electronics", "Laptop", 52999, 0.80, 0.05),
    ("Electronics", "Headphones", 1999, 0.60, 0.20),
    ("Fashion", "Sneakers", 2499, 0.55, 0.12),
    ("Fashion", "Jacket", 3499, 0.55, 0.08),
    ("Home & Kitchen", "Mixer Grinder", 2999, 0.62, 0.10),
    ("Beauty", "Skincare Kit", 899, 0.45, 0.12),
    ("Sports", "Yoga Mat", 799, 0.50, 0.08),
    ("Books", "Textbook", 599, 0.65, 0.10),
    ("Groceries", "Snack Pack", 249, 0.70, 0.05),
]

CITIES = ["Mumbai", "Delhi", "Bengaluru", "Hyderabad", "Chennai", "Kolkata", "Pune",
          "Ahmedabad", "Jaipur", "Lucknow", "Kochi", "Chandigarh", "Bhubaneswar", "Dhanbad"]
CITY_P = [.14, .13, .13, .10, .09, .08, .08, .06, .05, .04, .03, .02, .02, .03]

PAYMENTS = ["UPI", "Credit Card", "Debit Card", "EMI", "Cash on Delivery", "Net Banking"]
PAYMENT_P_DEFAULT = [.35, .15, .15, .05, .20, .10]
PAYMENT_P_EXPENSIVE = [.25, .20, .10, .25, .10, .10]  # orders above INR 10,000 use EMI more

DELIVERY_TYPES = ["Standard", "Express", "Same-day"]
DELIVERY_P = [.6, .3, .1]
DELIVERY_BASE_RATING = {"Standard": 3.6, "Express": 4.0, "Same-day": 4.4}

DISCOUNTS = [0.0, 0.05, 0.10, 0.20, 0.30, 0.50]
DISCOUNT_P = [.35, .15, .15, .15, .10, .10]

STATUSES = ["Delivered", "Cancelled", "Returned"]
STATUS_P = [.82, .06, .12]


def generate(path: Path = RAW_PATH, seed: int = SEED) -> pd.DataFrame:
    rng = np.random.default_rng(seed)

    weights = np.array([p[4] for p in PRODUCTS])
    pidx = rng.choice(len(PRODUCTS), N_ORDERS, p=weights / weights.sum())
    list_price = np.array([PRODUCTS[i][2] for i in pidx], dtype=float)
    cost_ratio = np.array([PRODUCTS[i][3] for i in pidx])

    start = pd.Timestamp("2025-01-01")
    n_days = (pd.Timestamp("2026-06-30") - start).days
    order_dates = start + pd.to_timedelta(rng.integers(0, n_days + 1, N_ORDERS), unit="D")

    expensive = list_price > 10_000
    payment = np.where(
        expensive,
        rng.choice(PAYMENTS, N_ORDERS, p=PAYMENT_P_EXPENSIVE),
        rng.choice(PAYMENTS, N_ORDERS, p=PAYMENT_P_DEFAULT),
    )

    delivery = rng.choice(DELIVERY_TYPES, N_ORDERS, p=DELIVERY_P)
    base = pd.Series(delivery).map(DELIVERY_BASE_RATING).to_numpy()
    rating = np.clip(np.round(base + rng.normal(0, 0.8, N_ORDERS)), 1, 5)

    status = rng.choice(STATUSES, N_ORDERS, p=STATUS_P)
    rating = np.where(status == "Cancelled", np.nan, rating)  # cancelled orders are never rated

    df = pd.DataFrame({
        "order_id": [f"ORD{i:06d}" for i in range(1, N_ORDERS + 1)],
        "order_date": order_dates.strftime("%Y-%m-%d"),
        "customer_id": [f"C{c:05d}" for c in rng.integers(1, N_CUSTOMERS + 1, N_ORDERS)],
        "city": rng.choice(CITIES, N_ORDERS, p=CITY_P),
        "category": [PRODUCTS[i][0] for i in pidx],
        "product": [PRODUCTS[i][1] for i in pidx],
        "list_price": list_price,
        "cost_per_unit": np.round(list_price * cost_ratio, 2),
        "quantity": rng.integers(1, 4, N_ORDERS),
        "discount": rng.choice(DISCOUNTS, N_ORDERS, p=DISCOUNT_P),
        "payment_method": payment,
        "delivery_type": delivery,
        "rating": rating,
        "status": status,
    })

    # Deliberate messiness for the cleaning step to handle.
    duplicates = df.sample(30, random_state=seed)
    df = pd.concat([df, duplicates], ignore_index=True)
    df.loc[df.sample(40, random_state=seed + 1).index, "city"] = None
    df.loc[df.sample(20, random_state=seed + 2).index, "quantity"] = 0
    df.loc[df.sample(15, random_state=seed + 3).index, "list_price"] = None
    df.loc[df.sample(10, random_state=seed + 4).index, "order_date"] = "31-02-2025"  # not a real date

    path.parent.mkdir(parents=True, exist_ok=True)
    df.to_csv(path, index=False)
    return df


if __name__ == "__main__":
    out = generate()
    print(f"Wrote {len(out):,} raw rows to {RAW_PATH}")
