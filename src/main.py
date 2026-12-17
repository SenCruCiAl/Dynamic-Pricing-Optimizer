"""CLI entrypoint for the Dynamic Pricing Optimization Engine."""

from __future__ import annotations

import argparse
import logging
from pathlib import Path
from typing import IO

import numpy as np
import pandas as pd

from analysis import plot_demand_curve, plot_profit_curve, run_sensitivity_analysis
from demand_model import DemandModeler
from optimizer import optimize_price
from simulator import DemandSimulator
from utils import DATA_DIR, MODELS_DIR, RESULTS_DIR, ensure_directories, save_json, setup_logging

LOGGER = logging.getLogger(__name__)


def parse_args(argv: list[str] | None = None) -> argparse.Namespace:
    """Parse command-line arguments."""
    parser = argparse.ArgumentParser(description="Dynamic Pricing Optimization Engine")
    parser.add_argument("--data", type=Path, help="CSV of real sales with 'price' and 'demand' columns")
    parser.add_argument("--min_price", type=float, help="Minimum allowed price (default: 10, or lowest in --data)")
    parser.add_argument("--max_price", type=float, help="Maximum allowed price (default: 100, or highest in --data)")
    parser.add_argument("--unit_cost", type=float, default=0.0, help="Cost per unit; 0 maximizes revenue")
    parser.add_argument("--elasticity", type=float, default=1.4, help="Elasticity of the synthetic data")
    parser.add_argument("--samples", type=int, default=300, help="Number of synthetic observations")
    return parser.parse_args(argv)


def load_sales(path: Path | IO[str]) -> pd.DataFrame:
    """Load real sales and drop rows that cannot be modeled."""
    data = pd.read_csv(path)
    missing = {"price", "demand"} - set(data.columns)
    if missing:
        raise ValueError(f"The sales data is missing columns: {', '.join(sorted(missing))}")
    data = data[["price", "demand"]].apply(pd.to_numeric, errors="coerce")
    usable = data[np.isfinite(data).all(axis=1) & (data > 0).all(axis=1)].reset_index(drop=True)
    if len(usable) < len(data):
        LOGGER.warning("Dropped %s rows without a positive price and demand", len(data) - len(usable))
    if len(usable) < 20 or usable["price"].nunique() < 5:
        raise ValueError("Need at least 20 sales rows and 5 different prices.")
    return usable


def check_prices(
    sales: pd.DataFrame | None, min_price: float | None, max_price: float | None, unit_cost: float
) -> tuple[float, float]:
    """Fill in the default price range and reject ranges the model cannot answer for."""
    default_min, default_max = (10.0, 100.0) if sales is None else (sales["price"].min(), sales["price"].max())
    min_price = float(default_min if min_price is None else min_price)
    max_price = float(default_max if max_price is None else max_price)

    if min_price <= 0 or max_price <= 0:
        raise ValueError("Prices must be above 0.")
    if min_price >= max_price:
        raise ValueError("The lowest price must be below the highest price.")
    if not 0 <= unit_cost < max_price:
        raise ValueError("The unit cost must be at least 0 and below the highest price.")
    if sales is not None and (min_price < default_min or max_price > default_max):
        raise ValueError(f"Prices must stay within the observed prices {default_min:.2f} to {default_max:.2f}.")
    return min_price, max_price


def main(argv: list[str] | None = None) -> dict:
    """Run full optimization workflow and return the saved results."""
    setup_logging()
    args = parse_args(argv)
    sales = load_sales(args.data) if args.data else None

    min_price, max_price = check_prices(sales, args.min_price, args.max_price, args.unit_cost)

    ensure_directories()

    if sales is None:
        simulator = DemandSimulator()
        dataset = simulator.generate(min_price, max_price, n_samples=args.samples, elasticity=args.elasticity)
        simulator.save(dataset, DATA_DIR / "demand_data.csv")
        run_sensitivity_analysis(
            min_price=min_price,
            max_price=max_price,
            elasticity_values=[0.8, 1.0, 1.2, 1.4, 1.8],
            output_path=RESULTS_DIR / "elasticity_sensitivity.png",
            unit_cost=args.unit_cost,
        )
    else:
        dataset = sales

    modeler = DemandModeler()
    artifacts = modeler.fit(dataset)
    elasticity, elasticity_se = modeler.estimate_elasticity(dataset)
    modeler.save(str(MODELS_DIR / "demand_model.pkl"))

    best = optimize_price(modeler.predict, min_price, max_price, args.unit_cost)

    price_grid = np.linspace(min_price, max_price, 200)
    demand = np.maximum(modeler.predict(price_grid), 0.0)
    plot_demand_curve(price_grid, demand, RESULTS_DIR / "demand_curve.png", dataset)
    plot_profit_curve(
        price_grid, (price_grid - args.unit_cost) * demand, best.optimal_price, RESULTS_DIR / "profit_curve.png"
    )

    result = {
        "data": str(args.data) if args.data else "synthetic",
        "rows": len(dataset),
        "min_price": min_price,
        "max_price": max_price,
        "unit_cost": args.unit_cost,
        "simulated_elasticity": None if args.data else args.elasticity,
        "estimated_elasticity": elasticity,
        "elasticity_standard_error": elasticity_se,
        "selected_model": artifacts.selected_model_name,
        "cv_r2": artifacts.cv_r2,
        "optimal_price": best.optimal_price,
        "expected_demand": best.expected_demand,
        "expected_revenue": best.expected_revenue,
        "expected_profit": best.expected_profit,
        "at_price_bound": best.at_price_bound,
    }
    output_json = RESULTS_DIR / "optimal_price.json"
    save_json(result, output_json)
    LOGGER.info("Workflow complete. Results written to %s", output_json)
    return result


if __name__ == "__main__":
    main()
