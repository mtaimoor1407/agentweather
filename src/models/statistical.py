"""Statistical time-series model family using SARIMAX (statsmodels)."""

from __future__ import annotations

import logging
import warnings
from typing import Optional

import numpy as np
import pandas as pd
from statsmodels.tsa.statespace.sarimax import SARIMAX

logger = logging.getLogger(__name__)


class SarimaxForecaster:
    """SARIMAX(p,d,q) with exogenous diurnal features for 24h-ahead forecasting.

    We cap the training window (`max_history`) so CI runs remain fast and responsive
    while preserving recent seasonal dynamics.
    """

    def __init__(
        self,
        order: tuple[int, int, int] = (1, 0, 1),
        seasonal_order: tuple[int, int, int, int] = (0, 0, 0, 0),
        max_history: int = 720,
    ) -> None:
        self.order = order
        self.seasonal_order = seasonal_order
        self.max_history = max_history
        self._model_fit = None
        self._exog_cols: list[str] = []
        self._fallback_mean: float = 0.0

    def _select_exog(self, X: pd.DataFrame) -> pd.DataFrame:
        preferred = ["hour_sin", "hour_cos", "month_sin", "month_cos"]
        cols = [c for c in preferred if c in X.columns]
        self._exog_cols = cols
        if not cols:
            return pd.DataFrame(index=X.index)
        return X[cols].astype(float).ffill().bfill().fillna(0.0)

    def fit(self, X: pd.DataFrame, y: pd.Series) -> "SarimaxForecaster":
        y_clean = pd.Series(y, dtype=float).reset_index(drop=True)
        X_clean = X.reset_index(drop=True)
        if len(y_clean) > self.max_history:
            y_clean = y_clean.iloc[-self.max_history :].reset_index(drop=True)
            X_clean = X_clean.iloc[-self.max_history :].reset_index(drop=True)

        self._fallback_mean = float(y_clean.mean()) if not y_clean.empty else 0.0
        exog = self._select_exog(X_clean)

        with warnings.catch_warnings():
            warnings.simplefilter("ignore")
            try:
                model = SARIMAX(
                    y_clean,
                    exog=exog if not exog.empty else None,
                    order=self.order,
                    seasonal_order=self.seasonal_order,
                    enforce_stationarity=False,
                    enforce_invertibility=False,
                )
                self._model_fit = model.fit(disp=False, maxiter=60)
            except Exception as exc:
                logger.warning("SARIMAX fit failed (%s); using mean fallback.", exc)
                self._model_fit = None
        return self

    def predict(self, X: pd.DataFrame) -> np.ndarray:
        n = len(X)
        if n == 0:
            return np.array([], dtype=float)
        if self._model_fit is None:
            return np.full(n, self._fallback_mean, dtype=float)

        exog: Optional[pd.DataFrame] = None
        if self._exog_cols:
            exog = X[self._exog_cols].astype(float).ffill().bfill().fillna(0.0).reset_index(drop=True)
        with warnings.catch_warnings():
            warnings.simplefilter("ignore")
            try:
                preds = self._model_fit.forecast(steps=n, exog=exog)
                arr = np.asarray(preds, dtype=float)
                if not np.all(np.isfinite(arr)):
                    arr = np.nan_to_num(arr, nan=self._fallback_mean)
                return arr
            except Exception as exc:
                logger.warning("SARIMAX forecast failed (%s); using mean fallback.", exc)
                return np.full(n, self._fallback_mean, dtype=float)
