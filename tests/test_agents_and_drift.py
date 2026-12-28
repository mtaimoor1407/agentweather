"""Unit tests for alert hazard rules and statistical drift detection."""

import numpy as np
import pandas as pd

from src.agents.alert_rules import build_fallback_alert_text, evaluate_hazard_rules
from src.monitoring.drift import compute_psi, detect_data_drift, detect_model_drift


def test_hazard_rules_cover_all_six_metrics():
    summary = {
        "aqi": {"max": 220, "min": 120},
        "temperature_c": {"max": 43, "min": 28},
        "precipitation_mm": {"max": 16, "min": 0},
        "rain_probability": {"max": 90, "min": 10},
        "humidity_pct": {"max": 92, "min": 40},
        "uv_index": {"max": 11.5, "min": 0},
        "wind_speed_ms": {"max": 18.0, "min": 2},
    }
    rules = evaluate_hazard_rules(summary)
    metrics_flagged = {r["metric"] for r in rules}
    assert metrics_flagged == {
        "aqi",
        "temperature_c",
        "precipitation_mm",
        "humidity_pct",
        "uv_index",
        "wind_speed_ms",
    }
    card = build_fallback_alert_text(rules[0], "Lahore")
    assert all(k in card for k in ("headline", "general_public", "sensitive_groups", "outdoor_workers"))


def test_data_drift_psi_detects_shift():
    rng = np.random.default_rng(42)
    ref = pd.DataFrame({"aqi": rng.normal(100, 10, 300)})
    same = pd.DataFrame({"aqi": rng.normal(100, 10, 60)})
    shifted = pd.DataFrame({"aqi": rng.normal(180, 15, 60)})

    assert compute_psi(ref["aqi"].to_numpy(), same["aqi"].to_numpy()) < 0.25
    events = detect_data_drift(ref, shifted, metrics=["aqi"], psi_threshold=0.25)
    assert len(events) == 1
    assert events[0]["detected"] is True
    assert events[0]["action_taken"] == "trigger_retrain"


def test_model_drift_detects_error_spike():
    ts = pd.date_range("2026-12-20", periods=12, freq="h", tz="UTC")
    obs = pd.DataFrame({"timestamp": ts, "temperature_c": np.full(12, 30.0)})
    fc = pd.DataFrame({"target_time": ts, "metric": "temperature_c", "forecast_value": np.full(12, 20.0)})
    events = detect_model_drift(fc, obs, validation_maes={"temperature_c": 2.0}, metrics=["temperature_c"], mae_ratio_threshold=1.35)
    assert len(events) == 1
    assert events[0]["detected"] is True
    assert events[0]["score"] == 5.0
