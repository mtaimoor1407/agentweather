"""Classical ML models: Ridge Regression, Random Forest Regressor, and Rain Classifier."""

from __future__ import annotations

import numpy as np
import pandas as pd
from sklearn.ensemble import RandomForestClassifier, RandomForestRegressor
from sklearn.impute import SimpleImputer
from sklearn.linear_model import Ridge
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler


def build_ridge_model(alpha: float = 10.0) -> Pipeline:
    """Standardized Ridge Regression pipeline (robust to collinear lag features)."""
    return Pipeline(
        [
            ("imputer", SimpleImputer(strategy="median")),
            ("scaler", StandardScaler()),
            ("model", Ridge(alpha=alpha)),
        ]
    )


def build_random_forest_model(
    n_estimators: int = 120,
    max_depth: int = 14,
    random_state: int = 42,
) -> Pipeline:
    """Random Forest Regressor pipeline (also powers SHAP TreeExplainer)."""
    return Pipeline(
        [
            ("imputer", SimpleImputer(strategy="median")),
            (
                "model",
                RandomForestRegressor(
                    n_estimators=n_estimators,
                    max_depth=max_depth,
                    min_samples_leaf=3,
                    n_jobs=-1,
                    random_state=random_state,
                ),
            ),
        ]
    )


def build_rain_classifier(
    n_estimators: int = 120,
    max_depth: int = 12,
    random_state: int = 42,
) -> Pipeline:
    """Random Forest Classifier predicting calibrated rain probability 24h ahead."""
    return Pipeline(
        [
            ("imputer", SimpleImputer(strategy="median")),
            (
                "model",
                RandomForestClassifier(
                    n_estimators=n_estimators,
                    max_depth=max_depth,
                    min_samples_leaf=3,
                    class_weight="balanced",
                    n_jobs=-1,
                    random_state=random_state,
                ),
            ),
        ]
    )


class SafeClassifierWrapper:
    """Handles edge cases where the training slice contains only a single class (e.g., dry week)."""

    def __init__(self, pipeline: Pipeline) -> None:
        self.pipeline = pipeline
        self.single_class_value: float | None = None

    def fit(self, X: pd.DataFrame, y: pd.Series) -> "SafeClassifierWrapper":
        y_arr = np.asarray(y, dtype=int)
        unique = np.unique(y_arr)
        if len(unique) < 2:
            self.single_class_value = float(unique[0]) if len(unique) == 1 else 0.0
        else:
            self.single_class_value = None
            self.pipeline.fit(X, y_arr)
        return self

    def predict_proba_positive(self, X: pd.DataFrame) -> np.ndarray:
        if self.single_class_value is not None:
            return np.full(len(X), self.single_class_value, dtype=float)
        probs = self.pipeline.predict_proba(X)
        return probs[:, 1]
