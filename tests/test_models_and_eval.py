"""Unit tests for evaluation metrics, time-based splits, and model promotion rules."""

import numpy as np
import pandas as pd

from src.models.baselines import Naive24hBaseline
from src.models.classical import build_random_forest_model, build_ridge_model
from src.models.evaluation import (
    compute_regression_metrics,
    should_replace_champion,
    time_based_split,
)


def test_time_based_split_preserves_order():
    df = pd.DataFrame(
        {
            "timestamp": pd.date_range("2026-10-01", periods=100, freq="h", tz="UTC"),
            "val": np.arange(100),
        }
    )
    train, val = time_based_split(df, val_fraction=0.2, min_val_rows=20)
    assert len(train) == 80 and len(val) == 20
    assert train["timestamp"].max() < val["timestamp"].min()


def test_should_replace_champion_logic():
    assert should_replace_champion(2.0, None) is True
    assert should_replace_champion(1.8, 2.0) is True
    assert should_replace_champion(2.1, 2.0) is False
    assert should_replace_champion(float("nan"), 2.0) is False


def test_baseline_and_classical_models_predict():
    X = pd.DataFrame({"aqi": np.linspace(50, 150, 60), "hour_sin": np.sin(np.linspace(0, 6, 60))})
    y = pd.Series(np.linspace(55, 155, 60))

    b = Naive24hBaseline("aqi").fit(X, y)
    assert len(b.predict(X)) == 60

    r = build_ridge_model().fit(X, y)
    m_r = compute_regression_metrics(y.to_numpy(), r.predict(X))
    assert m_r["rmse"] >= 0.0

    rf = build_random_forest_model(n_estimators=10).fit(X, y)
    m_rf = compute_regression_metrics(y.to_numpy(), rf.predict(X))
    assert m_rf["r2"] > 0.8
