"""Demand model training and elasticity estimation."""

from __future__ import annotations

import logging
from dataclasses import dataclass, field

import joblib
import numpy as np
import pandas as pd
from scipy.stats import linregress
from sklearn.compose import TransformedTargetRegressor
from sklearn.ensemble import RandomForestRegressor
from sklearn.linear_model import LinearRegression
from sklearn.model_selection import KFold, cross_val_score
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import FunctionTransformer

LOGGER = logging.getLogger(__name__)


@dataclass
class DemandModelArtifacts:
    """The selected model, refitted on all data, and every candidate's held-out score."""

    model: object
    selected_model_name: str
    cv_r2: dict[str, float] = field(default_factory=dict)


class DemandModeler:
    """Train demand estimators and expose prediction helpers."""

    def __init__(self, random_state: int = 42) -> None:
        self.random_state = random_state
        self.artifacts: DemandModelArtifacts | None = None

    def _candidates(self) -> dict[str, object]:
        return {
            "constant_elasticity": TransformedTargetRegressor(
                make_pipeline(FunctionTransformer(np.log), LinearRegression()), func=np.log, inverse_func=np.exp
            ),
            "linear_regression": LinearRegression(),
            "random_forest": RandomForestRegressor(
                n_estimators=250, min_samples_leaf=3, random_state=self.random_state
            ),
        }

    def fit(self, data: pd.DataFrame) -> DemandModelArtifacts:
        """Fit price -> demand, choosing the model with the best 5-fold cross-validated R²."""
        x = data[["price"]].to_numpy()
        y = data["demand"].to_numpy()
        folds = KFold(5, shuffle=True, random_state=self.random_state)

        models = self._candidates()
        scores = {name: float(cross_val_score(m, x, y, cv=folds, scoring="r2").mean()) for name, m in models.items()}
        selected = max(scores, key=scores.get)

        self.artifacts = DemandModelArtifacts(models[selected].fit(x, y), selected, scores)
        LOGGER.info("Cross-validated R2: %s. Selected %s", scores, selected)
        return self.artifacts

    def predict(self, prices: np.ndarray) -> np.ndarray:
        """Predict demand for given prices using selected model."""
        if self.artifacts is None:
            raise RuntimeError("Model must be fitted before prediction.")
        return self.artifacts.model.predict(np.asarray(prices).reshape(-1, 1))

    @staticmethod
    def estimate_elasticity(data: pd.DataFrame) -> tuple[float, float]:
        """Estimate price elasticity and its standard error via log-log regression."""
        fit = linregress(np.log(data["price"]), np.log(data["demand"]))
        LOGGER.info("Estimated elasticity: %.4f (SE %.4f)", fit.slope, fit.stderr)
        return float(fit.slope), float(fit.stderr)

    def save(self, output_path: str) -> None:
        """Persist trained artifacts via joblib."""
        if self.artifacts is None:
            raise RuntimeError("Cannot save before fitting model.")

        joblib.dump(
            {
                "selected_model_name": self.artifacts.selected_model_name,
                "model": self.artifacts.model,
                "cv_r2": self.artifacts.cv_r2,
            },
            output_path,
        )
        LOGGER.info("Saved demand model artifacts to %s", output_path)
