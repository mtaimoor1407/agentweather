"""Naive persistence baseline: predicts that t + 24h equals the value at time t."""

from __future__ import annotations

import numpy as np
import pandas as pd


class Naive24hBaseline:
    """Predicts target_{metric} as the current observation {metric} (24h persistence)."""

    def __init__(self, metric: str) -> None:
        self.metric = metric
        self.name = "naive_24h"

    def fit(self, X: pd.DataFrame, y: pd.Series) -> "Naive24hBaseline":
        return self

    def predict(self, X: pd.DataFrame) -> np.ndarray:
        if self.metric in X.columns:
            return X[self.metric].to_numpy(dtype=float)
        lag_col = f"{self.metric}_lag_24h"
        if lag_col in X.columns:
            return X[lag_col].to_numpy(dtype=float)
        return np.zeros(len(X), dtype=float)
