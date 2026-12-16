"""Check the study's estimator on simulated shops where the true elasticity is known."""

import sys
from pathlib import Path

import numpy as np
import pandas as pd
import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))

from elasticity_study import elasticity, placebo_panel  # noqa: E402


@pytest.fixture
def panel():
    """200 products, 40 weeks; half raise their price in week 20, when seasonal demand also rises."""
    rng = np.random.default_rng(0)
    rows = [
        (f"P{p}", week, price, 2 + 0.02 * p + 0.03 * week - 0.6 * np.log(price) + rng.normal(0, 0.1))
        for p in range(200)
        for week in range(40)
        for price in [(1 + p % 7) * (1.2 if p % 2 and week >= 20 else 1.0)]
    ]
    data = pd.DataFrame(rows, columns=["StockCode", "week", "price", "log_demand"])
    data["log_price"] = np.log(data["price"])
    return data


def test_controls_recover_the_true_elasticity(panel):
    slope, se = elasticity(panel)
    assert slope == pytest.approx(-0.6, abs=0.1) and 0 < se < 0.1


def test_without_week_effects_the_season_hides_the_price_effect(panel):
    assert elasticity(panel, week_effects=False)[0] > 0


def test_placebo_finds_nothing(panel):
    slope, se = elasticity(placebo_panel(panel))
    assert abs(slope) < 3 * se + 0.02
