"""Profit optimization helpers."""

from __future__ import annotations

import logging
from dataclasses import dataclass
from typing import Callable

import numpy as np

LOGGER = logging.getLogger(__name__)


@dataclass
class OptimizationResult:
    """Result of optimal price search."""

    optimal_price: float
    expected_demand: float
    expected_revenue: float
    expected_profit: float
    at_price_bound: bool


def optimize_price(
    demand_predictor: Callable[[np.ndarray], np.ndarray],
    min_price: float,
    max_price: float,
    unit_cost: float = 0.0,
    n_grid: int = 5000,
) -> OptimizationResult:
    """Find the price in [min_price, max_price] with the highest expected profit.

    Searches the whole range: a local optimizer gets stuck on the flat steps of a random forest.
    With unit_cost=0 this maximizes revenue.
    """
    prices = np.linspace(min_price, max_price, n_grid)
    demand = np.maximum(demand_predictor(prices), 0.0)
    profit = (prices - unit_cost) * demand
    best = int(np.argmax(profit))

    result = OptimizationResult(
        optimal_price=float(prices[best]),
        expected_demand=float(demand[best]),
        expected_revenue=float(prices[best] * demand[best]),
        expected_profit=float(profit[best]),
        at_price_bound=best in (0, n_grid - 1),
    )

    LOGGER.info(
        "Optimization complete. optimal_price=%.2f expected_profit=%.2f",
        result.optimal_price,
        result.expected_profit,
    )
    if result.at_price_bound:
        LOGGER.warning("The best price is at the edge of the allowed range, so the true optimum may lie outside it.")
    return result
