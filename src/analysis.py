"""Sensitivity analysis and visualization utilities."""

from __future__ import annotations

import logging
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

from simulator import DemandSimulator

LOGGER = logging.getLogger(__name__)

plt.rcParams["axes.grid"] = True
plt.rcParams["grid.alpha"] = 0.3


def plot_demand_curve(
    prices: np.ndarray, demand: np.ndarray, output_path: Path, observed: pd.DataFrame
) -> None:
    """Plot modeled demand curve over the observed sales."""
    output_path.parent.mkdir(parents=True, exist_ok=True)
    fig, ax = plt.subplots(figsize=(9, 5))
    ax.scatter(observed["price"], observed["demand"], s=12, alpha=0.4, color="gray", label="Observed")
    ax.plot(prices, demand, color="tab:blue", linewidth=2, label="Model")
    ax.legend()
    ax.set_title("Demand Curve")
    ax.set_xlabel("Price")
    ax.set_ylabel("Predicted Demand")
    fig.tight_layout()
    fig.savefig(output_path)
    plt.close(fig)
    LOGGER.info("Saved demand curve to %s", output_path)


def plot_profit_curve(prices: np.ndarray, profit: np.ndarray, best_price: float, output_path: Path) -> None:
    """Plot modeled profit curve and the chosen price."""
    output_path.parent.mkdir(parents=True, exist_ok=True)
    fig, ax = plt.subplots(figsize=(9, 5))
    ax.plot(prices, profit, color="tab:green", linewidth=2)
    ax.axvline(best_price, color="black", linestyle="--", label=f"Best price {best_price:.2f}")
    ax.legend()
    ax.set_title("Profit Curve")
    ax.set_xlabel("Price")
    ax.set_ylabel("Expected Profit")
    fig.tight_layout()
    fig.savefig(output_path)
    plt.close(fig)
    LOGGER.info("Saved profit curve to %s", output_path)


def run_sensitivity_analysis(
    min_price: float,
    max_price: float,
    elasticity_values: list[float],
    output_path: Path,
    unit_cost: float = 0.0,
) -> None:
    """Generate and plot profit curves across multiple elasticity assumptions."""
    simulator = DemandSimulator(noise_std=0.0)
    prices = np.linspace(min_price, max_price, 200)

    output_path.parent.mkdir(parents=True, exist_ok=True)
    fig, ax = plt.subplots(figsize=(10, 6))

    for elasticity in elasticity_values:
        synthetic = simulator.generate(
            min_price=min_price,
            max_price=max_price,
            n_samples=len(prices),
            elasticity=elasticity,
        )
        demand = synthetic["true_deterministic_demand"].to_numpy()
        profit = (synthetic["price"].to_numpy() - unit_cost) * demand
        sort_idx = np.argsort(synthetic["price"].to_numpy())
        ax.plot(
            synthetic["price"].to_numpy()[sort_idx],
            profit[sort_idx],
            linewidth=2,
            label=f"Elasticity={elasticity:.2f}",
        )

    ax.set_title("Profit Sensitivity to Elasticity")
    ax.set_xlabel("Price")
    ax.set_ylabel("Profit")
    ax.legend()
    fig.tight_layout()
    fig.savefig(output_path)
    plt.close(fig)
    LOGGER.info("Saved elasticity sensitivity plot to %s", output_path)
