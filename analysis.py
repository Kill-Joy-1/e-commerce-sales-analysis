"""Cleaning, profit, segmentation and insight logic for the e-commerce analysis.

Each function takes a DataFrame and returns new results, so the pipeline is
easy to test and re-run.

Definitions
-----------
- Net revenue = list price x quantity x (1 - discount)
- COGS (cost of goods sold) = cost per unit x quantity
- Realized revenue and gross profit count only Delivered orders.
  Cancelled and Returned orders contribute 0 (refund assumed, stock restocked).
- Gross profit = net revenue - COGS
- Average order value (AOV) = realized revenue / delivered orders
- Discount bands group orders by discount rate: 0%, 5-10%, 20-30%, 50%+
"""
import numpy as np
import pandas as pd

SOLD_STATUS = "Delivered"
DISCOUNT_BINS = [-0.001, 0, 0.10, 0.30, 1.0]
DISCOUNT_LABELS = ["0%", "5-10%", "20-30%", "50%+"]


def clean_orders(raw: pd.DataFrame) -> tuple[pd.DataFrame, dict]:
    """Remove duplicates and invalid rows, then add revenue and profit columns.

    Returns the cleaned frame and a log of how many rows each rule removed.
    """
    log = {"raw_rows": len(raw)}

    df = raw.drop_duplicates()
    log["exact_duplicates_removed"] = log["raw_rows"] - len(df)
    df = df.drop_duplicates(subset="order_id", keep="first")

    df["order_date"] = pd.to_datetime(df["order_date"], errors="coerce")
    bad_date = df["order_date"].isna()
    log["invalid_dates_dropped"] = int(bad_date.sum())
    df = df[~bad_date]

    bad_values = (df["quantity"].isna() | (df["quantity"] <= 0)
                  | df["list_price"].isna() | df["cost_per_unit"].isna())
    log["invalid_quantity_or_price_dropped"] = int(bad_values.sum())
    df = df[~bad_values].copy()

    df["city"] = df["city"].fillna("Unknown")
    df["discount"] = df["discount"].fillna(0.0).clip(0, 1)
    df["discount_band"] = pd.cut(df["discount"], bins=DISCOUNT_BINS, labels=DISCOUNT_LABELS)

    df["gross_sales"] = df["list_price"] * df["quantity"]
    df["net_revenue"] = df["gross_sales"] * (1 - df["discount"])
    df["cogs"] = df["cost_per_unit"] * df["quantity"]

    sold = df["status"].eq(SOLD_STATUS)
    df["realized_revenue"] = np.where(sold, df["net_revenue"], 0.0)
    df["gross_profit"] = np.where(sold, df["net_revenue"] - df["cogs"], 0.0)
    df["month"] = df["order_date"].dt.to_period("M")

    log["clean_rows"] = len(df)
    return df.reset_index(drop=True), log


def kpis(df: pd.DataFrame) -> dict:
    """Headline numbers for the whole period."""
    sold_count = int(df["status"].eq(SOLD_STATUS).sum())
    revenue = float(df["realized_revenue"].sum())
    profit = float(df["gross_profit"].sum())
    return {
        "total_orders": int(len(df)),
        "delivered_orders": sold_count,
        "unique_customers": int(df["customer_id"].nunique()),
        "realized_revenue_inr": round(revenue, 2),
        "gross_profit_inr": round(profit, 2),
        "gross_margin_pct": round(profit / revenue * 100, 2) if revenue else 0.0,
        "average_order_value_inr": round(revenue / sold_count, 2) if sold_count else 0.0,
        "return_rate_pct": round(float((df["status"] == "Returned").mean() * 100), 2),
        "cancellation_rate_pct": round(float((df["status"] == "Cancelled").mean() * 100), 2),
        "average_rating": round(float(df["rating"].mean()), 2),
        "date_range": f"{df['order_date'].min():%Y-%m-%d} to {df['order_date'].max():%Y-%m-%d}",
    }


def summarize_by(df: pd.DataFrame, by: str) -> pd.DataFrame:
    """Orders, revenue, profit, margin, AOV, return rate and rating for any column."""
    out = (df.groupby(by, observed=True)
             .agg(orders=("order_id", "count"),
                  delivered_orders=("status", lambda s: int((s == SOLD_STATUS).sum())),
                  units=("quantity", "sum"),
                  revenue=("realized_revenue", "sum"),
                  gross_profit=("gross_profit", "sum"),
                  return_rate_pct=("status", lambda s: (s == "Returned").mean() * 100),
                  avg_rating=("rating", "mean"))
             .reset_index()
             .sort_values("revenue", ascending=False))
    total = out["revenue"].sum()
    out["revenue_share_pct"] = out["revenue"] / total * 100 if total else 0.0
    out["margin_pct"] = np.where(out["revenue"] > 0, out["gross_profit"] / out["revenue"] * 100, 0.0)
    out["aov_inr"] = np.where(out["delivered_orders"] > 0, out["revenue"] / out["delivered_orders"], 0.0)
    return out.round(2).reset_index(drop=True)


def discount_band_summary(df: pd.DataFrame) -> pd.DataFrame:
    """Average profit per order for each discount band (delivered orders only)."""
    sold = df[df["status"].eq(SOLD_STATUS)]
    return (sold.groupby("discount_band", observed=True)
                .agg(orders=("order_id", "count"),
                     avg_order_value_inr=("realized_revenue", "mean"),
                     avg_profit_per_order_inr=("gross_profit", "mean"),
                     total_profit_inr=("gross_profit", "sum"),
                     loss_making_pct=("gross_profit", lambda s: (s < 0).mean() * 100))
                .reset_index()
                .round(2))


def monthly_sales(df: pd.DataFrame) -> pd.DataFrame:
    """Orders, revenue and profit per month, with month-over-month growth."""
    m = (df.groupby("month", observed=True)
           .agg(orders=("order_id", "count"),
                revenue=("realized_revenue", "sum"),
                gross_profit=("gross_profit", "sum"))
           .reset_index())
    m["month"] = m["month"].astype(str)
    m["revenue_mom_pct"] = m["revenue"].pct_change() * 100
    m["cumulative_revenue"] = m["revenue"].cumsum()
    return m.round(2)


def _score(s: pd.Series) -> pd.Series:
    """Score 1-5 where higher is better. Falls back to 3 for tiny datasets."""
    if len(s) < 5:
        return pd.Series(3, index=s.index)
    # rank(method="first") breaks ties so qcut always gets distinct bins
    return pd.qcut(s.rank(method="first"), 5, labels=[1, 2, 3, 4, 5]).astype(int)


def _label(row: pd.Series) -> str:
    if row["R"] >= 4 and row["F"] >= 4:
        return "Champions"
    if row["F"] >= 4:
        return "Loyal"
    if row["R"] >= 4 and row["F"] <= 2:
        return "New / Promising"
    if row["R"] <= 2 and row["F"] >= 3:
        return "At Risk"
    if row["R"] <= 2 and row["F"] <= 2:
        return "Lost"
    return "Needs Attention"


def rfm_segments(df: pd.DataFrame, as_of: pd.Timestamp | None = None) -> pd.DataFrame:
    """RFM scores and segments per customer, based on realized revenue.

    Recency: days since last delivered order (lower is better).
    Frequency: number of delivered orders.
    Monetary: total realized revenue.
    """
    as_of = as_of or df["order_date"].max() + pd.Timedelta(days=1)
    valid = df[df["realized_revenue"] > 0]
    rfm = (valid.groupby("customer_id")
                .agg(last_order=("order_date", "max"),
                     frequency=("order_id", "count"),
                     monetary=("realized_revenue", "sum"))
                .reset_index())
    rfm["recency_days"] = (as_of - rfm["last_order"]).dt.days
    rfm["R"] = _score(-rfm["recency_days"])  # negate so recent = high score
    rfm["F"] = _score(rfm["frequency"])
    rfm["M"] = _score(rfm["monetary"])
    rfm["segment"] = rfm.apply(_label, axis=1)
    rfm["monetary"] = rfm["monetary"].round(2)
    rfm["last_order"] = rfm["last_order"].dt.strftime("%Y-%m-%d")
    return rfm


def key_findings(category, discount_bands, payment, delivery) -> list[str]:
    """Plain-English findings computed from the summary tables, not hard-coded."""
    lines = []

    top = category.iloc[0]
    lines.append(
        f"{top['category']} generates {top['revenue_share_pct']:.1f}% of realized revenue "
        f"with a {top['return_rate_pct']:.1f}% return rate."
    )

    bands = discount_bands.set_index("discount_band")
    if "50%+" in bands.index:
        b = bands.loc["50%+"]
        lines.append(
            f"Orders with 50%+ discounts average INR {b['avg_profit_per_order_inr']:,.0f} profit "
            f"per order, and {b['loss_making_pct']:.1f}% of them are loss-making."
        )

    pay = payment.set_index("payment_method")
    if "EMI" in pay.index:
        others = pay.drop("EMI")["aov_inr"].mean()
        lines.append(
            f"EMI orders have an average order value of INR {pay.loc['EMI', 'aov_inr']:,.0f}, "
            f"versus about INR {others:,.0f} across the other payment methods."
        )

    dl = delivery.set_index("delivery_type")
    if {"Same-day", "Standard"}.issubset(dl.index):
        lines.append(
            f"Same-day delivery averages {dl.loc['Same-day', 'avg_rating']:.2f} stars, "
            f"compared with {dl.loc['Standard', 'avg_rating']:.2f} for standard delivery."
        )
    return lines
