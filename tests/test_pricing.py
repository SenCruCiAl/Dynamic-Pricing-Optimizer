"""Check the engine against demand curves whose best price is known exactly."""

import sys
from pathlib import Path

import numpy as np
import pandas as pd
import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))

from demand_model import DemandModeler  # noqa: E402
from main import load_sales, main  # noqa: E402
from optimizer import optimize_price  # noqa: E402
from simulator import DemandSimulator  # noqa: E402


def true_profit(price, elasticity, cost):
    return (price - cost) * 500 * (price / 50) ** -elasticity


@pytest.mark.parametrize("elasticity,cost", [(0.8, 0), (1.4, 0), (2.0, 0), (1.4, 20), (2.0, 20), (3.0, 30)])
@pytest.mark.parametrize("seed", [1, 2, 3])
def test_chosen_price_earns_almost_the_best_possible_profit(elasticity, cost, seed):
    data = DemandSimulator(random_seed=seed).generate(10, 100, 300, elasticity)
    modeler = DemandModeler()
    modeler.fit(data)
    chosen = optimize_price(modeler.predict, 10, 100, cost).optimal_price
    best = true_profit(np.linspace(10, 100, 9001), elasticity, cost).max()
    assert true_profit(chosen, elasticity, cost) >= 0.98 * best


def test_matches_the_textbook_markup():
    # Constant elasticity e and cost c: best price = c * e / (e - 1)
    result = optimize_price(lambda p: 500 * (p / 50) ** -2.0, 10, 100, unit_cost=20)
    assert result.optimal_price == pytest.approx(40, abs=0.05)
    assert not result.at_price_bound


def test_does_not_get_stuck_on_a_step_function():
    result = optimize_price(lambda p: np.where(p < 20, 100.0, np.where(p < 90, 10.0, 9.0)), 10, 100)
    assert result.optimal_price == pytest.approx(20, abs=0.05)


def test_elasticity_estimate():
    data = DemandSimulator(noise_std=0).generate(10, 100, 100, 1.4)
    assert DemandModeler.estimate_elasticity(data)[0] == pytest.approx(-1.4)


def test_real_data_rejects_prices_never_observed(tmp_path):
    path = tmp_path / "sales.csv"
    DemandSimulator().generate(10, 100)[["price", "demand"]].to_csv(path, index=False)
    with pytest.raises(ValueError, match="observed prices"):
        main(["--data", str(path), "--max_price", "500"])


def test_load_sales_validates_columns_and_drops_bad_rows(tmp_path):
    path = tmp_path / "sales.csv"
    pd.DataFrame({"price": [1, 2]}).to_csv(path, index=False)
    with pytest.raises(ValueError, match="missing columns"):
        load_sales(path)
    pd.DataFrame({"price": range(0, 40), "demand": range(40, 0, -1)}).to_csv(path, index=False)
    assert len(load_sales(path)) == 39
