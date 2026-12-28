"""Time-based splitting, evaluation metrics (RMSE, MAE, R²), and champion selection."""

from __future__ import annotations

from typing import Dict, Tuple

import numpy as np
import pandas as pd
from sklearn.metrics import mean_absolute_error, mean_squared_error, r2_score


def time_based_split(
    df: pd.DataFrame,
    val_fraction: float = 0.2,
    min_val_rows: int = 24,
) -> Tuple[pd.DataFrame, pd.DataFrame]:
    """Chronological train/validation split with zero shuffling or future leakage."""
    df_sorted = df.sort_values("timestamp").reset_index(drop=True)
    n = len(df_sorted)
    if n <= min_val_rows + 12:
        split_idx = max(1, int(n * (1.0 - val_fraction)))
    else:
        val_size = max(min_val_rows, int(n * val_fraction))
        split_idx = n - val_size
    return df_sorted.iloc[:split_idx].reset_index(drop=True), df_sorted.iloc[split_idx:].reset_index(drop=True)


def compute_regression_metrics(y_true: np.ndarray, y_pred: np.ndarray) -> Dict[str, float]:
    """Compute RMSE, MAE, and R² safely."""
    yt = np.asarray(y_true, dtype=float)
    yp = np.asarray(y_pred, dtype=float)
    mask = np.isfinite(yt) & np.isfinite(yp)
    yt, yp = yt[mask], yp[mask]
    if len(yt) == 0:
        return {"rmse": float("nan"), "mae": float("nan"), "r2": float("nan")}
    rmse = float(np.sqrt(mean_squared_error(yt, yp)))
    mae = float(mean_absolute_error(yt, yp))
    # Handle near-constant targets (e.g. precipitation during dry periods)
    r2 = float(r2_score(yt, yp)) if len(yt) >= 2 and np.std(yt) > 1e-9 else 0.0
    return {
        "rmse": round(rmse, 4),
        "mae": round(mae, 4),
        "r2": round(r2, 4),
    }


def should_replace_champion(
    challenger_rmse: float,
    champion_rmse: float | None,
    min_improvement: float = 0.0,
) -> bool:
    """Return True only when challenger strictly beats current champion on validation RMSE."""
    if not np.isfinite(challenger_rmse):
        return False
    if champion_rmse is None or not np.isfinite(champion_rmse):
        return True
    return challenger_rmse < (champion_rmse - min_improvement)
