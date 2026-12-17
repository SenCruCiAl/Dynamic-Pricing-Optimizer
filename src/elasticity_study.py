"""Estimate price elasticity from the UCI Online Retail data, with and without controls.

Usage: python src/elasticity_study.py path/to/online_retail.zip
Data:  https://archive.ics.uci.edu/dataset/352/online+retail (CC BY 4.0)
"""

from __future__ import annotations

import json
import sys
import zipfile
from pathlib import Path

import numpy as np
import pandas as pd

HOLD_WEEKS = 4  # a list price counts only if it was charged in at least this many weeks
PLACEBO_WEEKS = 8
WEB_RESULTS = Path(__file__).resolve().parents[1] / "web" / "study.json"


def load_sales(zip_path: str) -> pd.DataFrame:
    """Load UK product sales, without cancellations, duplicates or postage-type codes."""
    with zipfile.ZipFile(zip_path) as archive:
        sales = pd.read_excel(archive.open("Online Retail.xlsx"), dtype={"StockCode": str, "InvoiceNo": str})
    sales = sales.drop_duplicates()
    sales = sales[
        (sales["Quantity"] > 0)
        & (sales["UnitPrice"] > 0)
        & ~sales["InvoiceNo"].str.startswith("C")
        & (sales["Country"] == "United Kingdom")
        & sales["StockCode"].str.match(r"\d{5}")
    ].copy()
    sales["week"] = sales["InvoiceDate"].dt.to_period("W").dt.start_time
    return sales


def weekly_naive(sales: pd.DataFrame) -> pd.DataFrame:
    """Units sold and average price paid: what a simple price/demand table would contain."""
    weekly = (
        sales.assign(revenue=sales["Quantity"] * sales["UnitPrice"])
        .groupby(["StockCode", "week"], as_index=False)[["Quantity", "revenue"]]
        .sum()
    )
    weekly["log_price"] = np.log(weekly["revenue"] / weekly["Quantity"])
    weekly["log_demand"] = np.log(weekly["Quantity"])
    return weekly


def weekly_list_price(sales: pd.DataFrame, min_weeks: int) -> pd.DataFrame:
    """Orders and list price (the usual price paid by registered customers) per product and week."""
    groups = sales[sales["CustomerID"].notna()].groupby(["StockCode", "week"])
    weekly = pd.DataFrame(
        {"price": groups["UnitPrice"].agg(lambda p: p.mode().max()), "orders": groups["InvoiceNo"].nunique()}
    ).reset_index()
    weekly = weekly[~weekly["week"].isin([weekly["week"].min(), weekly["week"].max()])]  # partial weeks
    weekly = weekly[weekly.groupby("StockCode")["week"].transform("nunique") >= min_weeks]
    weekly = weekly[weekly.groupby(["StockCode", "price"])["week"].transform("size") >= HOLD_WEEKS].copy()
    weekly["log_price"] = np.log(weekly["price"])
    weekly["log_demand"] = np.log(weekly["orders"])
    return weekly


def elasticity(panel: pd.DataFrame, week_effects: bool = True, iterations: int = 200) -> tuple[float, float]:
    """Regress log demand on log price within products; standard error is clustered by product."""
    product = pd.factorize(panel["StockCode"])[0]
    groups = [product] + ([pd.factorize(panel["week"])[0]] if week_effects else [])

    def remove_effects(values: np.ndarray) -> np.ndarray:
        for _ in range(iterations if week_effects else 1):
            for group in groups:
                values = values - (np.bincount(group, values) / np.bincount(group))[group]
        return values

    x = remove_effects(panel["log_price"].to_numpy(float))
    y = remove_effects(panel["log_demand"].to_numpy(float))
    slope = x @ y / (x @ x)
    scores = np.bincount(product, x * (y - slope * x))
    n = len(scores)
    return float(slope), float(np.sqrt(scores @ scores * n / (n - 1)) / (x @ x))


def placebo_panel(panel: pd.DataFrame) -> pd.DataFrame:
    """Keep only weeks before each product's first price change and pretend it happened 8 weeks early."""
    parts = []
    for _, product in panel.sort_values("week").groupby("StockCode"):
        changed = (product["price"] != product["price"].iloc[0]).to_numpy()
        if not changed.any():
            parts.append(product)
        elif changed.argmax() >= 2 * PLACEBO_WEEKS:
            before = product.iloc[: changed.argmax()].copy()
            before.iloc[-PLACEBO_WEEKS:, before.columns.get_loc("log_price")] = product["log_price"].iloc[changed.argmax()]
            parts.append(before)
    return pd.concat(parts)


def main(zip_path: str) -> None:
    sales = load_sales(zip_path)
    naive = weekly_naive(sales)
    print("min_weeks products changed   naive (SE)     controlled (SE)   placebo (SE)")
    rows = []
    for min_weeks in (30, 40, 45):
        panel = weekly_list_price(sales, min_weeks)
        changed = (panel.groupby("StockCode")["price"].nunique() > 1).sum()
        estimates = (
            elasticity(naive[naive["StockCode"].isin(panel["StockCode"])], week_effects=False),
            elasticity(panel),
            elasticity(placebo_panel(panel)),
        )
        print(f"{min_weeks:9} {panel['StockCode'].nunique():8} {changed:7}", *(f"  {b:+.2f} ({se:.2f})  " for b, se in estimates))
        rows.append(
            {"min_weeks": min_weeks, "products": int(panel["StockCode"].nunique()), "changed": int(changed)}
            | {name: [round(v, 3) for v in pair] for name, pair in zip(("naive", "controlled", "placebo"), estimates)}
        )
    WEB_RESULTS.write_text(json.dumps(rows, indent=2) + "\n", encoding="utf-8")


if __name__ == "__main__":
    if len(sys.argv) != 2:
        sys.exit(__doc__)
    main(sys.argv[1])
