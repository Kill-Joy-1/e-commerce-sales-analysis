"""Run the full pipeline: load -> clean -> analyse -> save tables, charts and findings.

Usage:
    python run_analysis.py
"""
import json
from pathlib import Path

import matplotlib

matplotlib.use("Agg")  # write charts to files, no display needed
import matplotlib.pyplot as plt  # noqa: E402
import pandas as pd  # noqa: E402
import seaborn as sns  # noqa: E402

from analysis import (clean_orders, discount_band_summary, key_findings,  # noqa: E402
                      kpis, monthly_sales, rfm_segments, summarize_by)
from generate_data import RAW_PATH, generate  # noqa: E402

ROOT = Path(__file__).parent
PROCESSED_PATH = ROOT / "data" / "processed" / "orders_clean.csv"
OUT_TABLES = ROOT / "outputs" / "tables"
OUT_CHARTS = ROOT / "docs" / "charts"  # committed to git so the README can show them


def bar(data, x, y, title, path, horizontal=False):
    fig, ax = plt.subplots(figsize=(9, 5))
    if horizontal:
        sns.barplot(data=data, x=y, y=x, ax=ax, color="steelblue")
    else:
        sns.barplot(data=data, x=x, y=y, ax=ax, color="steelblue")
        ax.tick_params(axis="x", rotation=30)
    ax.set_title(title)
    fig.tight_layout()
    fig.savefig(path, dpi=120)
    plt.close(fig)


def main():
    sns.set_theme(style="whitegrid")

    if not RAW_PATH.exists():
        print("No raw data found, generating synthetic dataset...")
        generate()

    raw = pd.read_csv(RAW_PATH)
    clean, log = clean_orders(raw)

    PROCESSED_PATH.parent.mkdir(parents=True, exist_ok=True)
    OUT_TABLES.mkdir(parents=True, exist_ok=True)
    OUT_CHARTS.mkdir(parents=True, exist_ok=True)
    clean.to_csv(PROCESSED_PATH, index=False)

    headline = kpis(clean)
    category = summarize_by(clean, "category")
    city = summarize_by(clean, "city")
    product = summarize_by(clean, "product")
    payment = summarize_by(clean, "payment_method")
    delivery = summarize_by(clean, "delivery_type")
    bands = discount_band_summary(clean)
    monthly = monthly_sales(clean)
    rfm = rfm_segments(clean)
    segments = (rfm["segment"].value_counts()
                .rename_axis("segment").reset_index(name="customers"))
    findings = key_findings(category, bands, payment, delivery)

    tables = {
        "monthly_sales": monthly,
        "category_summary": category,
        "city_summary": city,
        "product_summary": product,
        "payment_summary": payment,
        "delivery_summary": delivery,
        "discount_band_summary": bands,
        "rfm_customers": rfm,
        "rfm_segments": segments,
    }
    for name, table in tables.items():
        table.to_csv(OUT_TABLES / f"{name}.csv", index=False)

    with open(OUT_TABLES / "kpis.json", "w") as f:
        json.dump({"cleaning_log": log, "kpis": headline, "findings": findings},
                  f, indent=2, default=str)

    # Charts
    fig, ax = plt.subplots(figsize=(10, 5))
    ax.plot(monthly["month"], monthly["revenue"], marker="o")
    ax.set_title("Monthly realized revenue (INR)")
    ax.set_xlabel("Month")
    ax.set_ylabel("Revenue (INR)")
    ax.tick_params(axis="x", rotation=45)
    fig.tight_layout()
    fig.savefig(OUT_CHARTS / "monthly_revenue.png", dpi=120)
    plt.close(fig)

    bar(category, "category", "revenue", "Revenue by category (INR)",
        OUT_CHARTS / "revenue_by_category.png")
    bar(city.head(10), "city", "revenue", "Top 10 cities by revenue (INR)",
        OUT_CHARTS / "top_cities.png", horizontal=True)
    bar(bands, "discount_band", "avg_profit_per_order_inr",
        "Average profit per order by discount band (INR)",
        OUT_CHARTS / "profit_by_discount_band.png")
    bar(delivery, "delivery_type", "avg_rating", "Average rating by delivery type",
        OUT_CHARTS / "rating_by_delivery.png")
    bar(payment.sort_values("aov_inr", ascending=False), "payment_method", "aov_inr",
        "Average order value by payment method (INR)",
        OUT_CHARTS / "aov_by_payment.png")
    bar(category, "category", "return_rate_pct", "Return rate by category (%)",
        OUT_CHARTS / "return_rate_by_category.png")

    # Console summary
    print("\n=== Cleaning log ===")
    for k, v in log.items():
        print(f"{k:35s} {v:>10,}")
    print("\n=== Headline KPIs ===")
    for k, v in headline.items():
        print(f"{k:35s} {v}")
    print("\n=== Key findings ===")
    for line in findings:
        print(f"- {line}")
    print("\n=== Average profit per discount band ===")
    print(bands.to_string(index=False))
    print(f"\nTables saved to {OUT_TABLES}")
    print(f"Charts saved to {OUT_CHARTS}")


if __name__ == "__main__":
    main()
