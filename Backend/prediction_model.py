"""
prediction_model.py — Supervised ML module for AQI forecasting.

Models
------
- RandomForestRegressor  (primary)
- LinearRegression       (baseline)

Evaluated on: MAE, RMSE, R²
Best model (lower RMSE) saved to models/aqi_predictor.pkl
"""

from __future__ import annotations

import json
import logging
from pathlib import Path
from typing import Any, Dict, Optional, Tuple

import joblib
import numpy as np
import pandas as pd
from sklearn.ensemble import RandomForestRegressor
from sklearn.linear_model import LinearRegression
from sklearn.metrics import mean_absolute_error, mean_squared_error, r2_score

try:
    from .utils import PATHS, setup_logging
except ImportError:
    from utils import PATHS, setup_logging

logger = logging.getLogger("aqi_system.prediction_model")


class AQIPredictor:
    """
    Trains, evaluates, and persists ML models for AQI regression.

    Usage
    -----
    >>> predictor = AQIPredictor()
    >>> predictor.train(X_train, y_train)
    >>> metrics = predictor.compare_models(X_test, y_test)
    >>> predictor.save()
    >>> aqi = predictor.predict(feature_dict)
    """

    def __init__(self, n_estimators: int = 200, random_state: int = 42) -> None:
        self.rf_model = RandomForestRegressor(
            n_estimators=n_estimators,
            max_depth=15,
            min_samples_split=5,
            n_jobs=-1,
            random_state=random_state,
        )
        self.lr_model = LinearRegression()
        self.best_model: Any = None
        self.best_model_name: str = ""
        self.feature_names: list = []
        self._metrics: Dict[str, Dict[str, float]] = {}

    # -----------------------------------------------------------------------
    # Training
    # -----------------------------------------------------------------------

    def train(
        self,
        X_train: pd.DataFrame,
        y_train: pd.Series,
    ) -> "AQIPredictor":
        """
        Fit both RandomForest and LinearRegression on the training set.

        Parameters
        ----------
        X_train : pd.DataFrame
            Scaled feature matrix.
        y_train : pd.Series
            Target AQI values.
        """
        self.feature_names = list(X_train.columns)
        logger.info("Training RandomForestRegressor …")
        self.rf_model.fit(X_train, y_train)
        logger.info("Training LinearRegression …")
        self.lr_model.fit(X_train, y_train)
        logger.info("Both models trained on %d samples.", len(X_train))
        return self

    # -----------------------------------------------------------------------
    # Evaluation
    # -----------------------------------------------------------------------

    def _evaluate(
        self, model: Any, X_test: pd.DataFrame, y_test: pd.Series, name: str
    ) -> Dict[str, float]:
        """Compute MAE, RMSE, R² for a model and cache results."""
        preds = model.predict(X_test)
        mae  = float(mean_absolute_error(y_test, preds))
        rmse = float(np.sqrt(mean_squared_error(y_test, preds)))
        r2   = float(r2_score(y_test, preds))
        metrics = {"MAE": round(mae, 4), "RMSE": round(rmse, 4), "R2": round(r2, 4)}
        self._metrics[name] = metrics
        logger.info(
            "%s → MAE=%.3f | RMSE=%.3f | R²=%.4f", name, mae, rmse, r2
        )
        return metrics

    def compare_models(
        self,
        X_test: pd.DataFrame,
        y_test: pd.Series,
    ) -> Dict[str, Dict[str, float]]:
        """
        Evaluate both models and select the best one by RMSE.

        Returns
        -------
        dict
            ``{"RandomForest": {...metrics}, "LinearRegression": {...metrics}}``
        """
        rf_metrics = self._evaluate(self.rf_model, X_test, y_test, "RandomForest")
        lr_metrics = self._evaluate(self.lr_model, X_test, y_test, "LinearRegression")

        if rf_metrics["RMSE"] <= lr_metrics["RMSE"]:
            self.best_model = self.rf_model
            self.best_model_name = "RandomForest"
        else:
            self.best_model = self.lr_model
            self.best_model_name = "LinearRegression"

        logger.info("Best model selected: %s", self.best_model_name)
        return self._metrics

    def select_best(self) -> str:
        """Return the name of the best model (requires compare_models call)."""
        if not self.best_model_name:
            raise RuntimeError("Call compare_models() first.")
        return self.best_model_name

    # -----------------------------------------------------------------------
    # Inference
    # -----------------------------------------------------------------------

    def predict(self, features: Dict[str, float]) -> float:
        """
        Predict AQI for a single feature vector.

        Parameters
        ----------
        features : dict
            Keys must match ``self.feature_names``.

        Returns
        -------
        float
            Predicted AQI value.
        """
        if self.best_model is None:
            raise RuntimeError("No model available. Train and select first.")
        X = pd.DataFrame([features])[self.feature_names]
        prediction = float(self.best_model.predict(X)[0])
        return max(0.0, round(prediction, 2))

    def get_feature_importance(self) -> Dict[str, float]:
        """
        Return feature importances (RF only; linear model returns abs coefficients).

        Returns
        -------
        dict
            ``{feature_name: importance_score}``
        """
        if isinstance(self.best_model, RandomForestRegressor):
            importances = self.best_model.feature_importances_
        elif isinstance(self.best_model, LinearRegression):
            importances = np.abs(self.best_model.coef_)
        else:
            return {}

        total = importances.sum() or 1.0
        return {
            f: round(float(imp / total), 6)
            for f, imp in zip(self.feature_names, importances)
        }

    # -----------------------------------------------------------------------
    # Persistence
    # -----------------------------------------------------------------------

    def save(self) -> Path:
        """Save the best model + metadata to models/aqi_predictor.pkl."""
        if self.best_model is None:
            raise RuntimeError("No best model selected. Call compare_models() first.")
        payload = {
            "model": self.best_model,
            "model_name": self.best_model_name,
            "feature_names": self.feature_names,
            "metrics": self._metrics,
        }
        out = PATHS["aqi_predictor"]
        joblib.dump(payload, out)
        logger.info("AQI predictor saved → %s", out)

        # Also persist metrics as JSON for the /metrics endpoint
        metrics_path = PATHS["metrics_cache"]
        with open(metrics_path, "w") as f:
            json.dump(self._metrics, f, indent=2)
        return out

    @classmethod
    def load(cls) -> "AQIPredictor":
        """Load a saved predictor from models/aqi_predictor.pkl."""
        payload = joblib.load(PATHS["aqi_predictor"])
        instance = cls()
        instance.best_model      = payload["model"]
        instance.best_model_name = payload["model_name"]
        instance.feature_names   = payload["feature_names"]
        instance._metrics        = payload["metrics"]
        logger.info("Loaded predictor: %s", instance.best_model_name)
        return instance

    def get_metrics(self) -> Dict[str, Dict[str, float]]:
        """Return cached evaluation metrics."""
        return self._metrics
