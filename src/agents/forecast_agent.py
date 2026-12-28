"""Node 1: Forecast Agent — loads champion models & latest features, emits 24h forecast."""

from __future__ import annotations

import json
import logging
from datetime import datetime, timedelta, timezone
from typing import Any, Dict, List

import joblib
import numpy as np
import pandas as pd

from src.agents.state import AgentWeatherState
from src.config import METRIC_UNITS, MODELS_DIR, TARGET_METRICS, settings
from src.features.engineering import deg_to_compass, wind_deg_from_sin_cos
from src.features.feature_store import FeatureStoreClient
from src.monitoring.ledger import MonitoringLedger

logger = logging.getLogger(__name__)


def _clamp_prediction(metric: str, val: float) -> float:
    if not np.isfinite(val):
        return 0.0
    if metric == "aqi":
        return float(np.clip(val, 0.0, 500.0))
    if metric == "humidity_pct":
        return float(np.clip(val, 0.0, 100.0))
    if metric in ("precipitation_mm", "uv_index", "wind_speed_ms"):
        return float(max(0.0, val))
    return float(val)


def forecast_agent_node(
    state: AgentWeatherState,
    store: FeatureStoreClient,
    ledger: MonitoringLedger,
) -> Dict[str, Any]:
    """Produce a 24-hour-ahead forecast for all six metrics using champion models."""
    run_id = state["run_id"]
    errors = list(state.get("errors", []))

    df = store.read_dataframe(settings.fg_features_name, settings.fg_features_version)
    if df.empty:
        msg = "Forecast Agent: no features available in Feature Store."
        logger.error(msg)
        errors.append(msg)
        return {"forecasts": [], "forecast_summary": {}, "errors": errors}

    latest_window = df.sort_values("timestamp").tail(settings.forecast_horizon_hours).reset_index(drop=True)
    last_row = latest_window.iloc[-1].to_dict()

    champion_meta_path = MODELS_DIR / "champion_metrics.json"
    champion_meta: Dict[str, Any] = {}
    if champion_meta_path.exists():
        champion_meta = json.loads(champion_meta_path.read_text(encoding="utf-8"))

    forecasts: List[Dict[str, Any]] = []
    summary: Dict[str, Dict[str, Any]] = {}

    for metric in TARGET_METRICS:
        model_path = MODELS_DIR / f"champion_{metric}.joblib"
        model_name = champion_meta.get(metric, {}).get("model_name", "naive_24h")
        preds: np.ndarray

        if model_path.exists():
            try:
                bundle = joblib.load(model_path)
                model = bundle["model"]
                feat_cols = bundle["feature_cols"]
                X_in = latest_window.reindex(columns=feat_cols).ffill().bfill().fillna(0.0)
                preds = np.asarray(model.predict(X_in), dtype=float)
                model_name = bundle.get("model_name", model_name)
            except Exception as exc:
                logger.warning("Failed loading champion model for %s (%s); using persistence.", metric, exc)
                preds = latest_window[metric].to_numpy(dtype=float) if metric in latest_window else np.zeros(len(latest_window))
                model_name = "naive_24h_fallback"
        else:
            preds = latest_window[metric].to_numpy(dtype=float) if metric in latest_window else np.zeros(len(latest_window))
            model_name = "naive_24h_fallback"

        clamped = [_clamp_prediction(metric, float(p)) for p in preds]
        base_times = pd.to_datetime(latest_window["timestamp"], utc=True)
        for ts, val in zip(base_times, clamped):
            target_ts = (ts + timedelta(hours=settings.forecast_horizon_hours)).to_pydatetime()
            forecasts.append(
                {
                    "metric": metric,
                    "target_time": target_ts.isoformat(),
                    "forecast_value": round(val, 2),
                    "model_name": model_name,
                }
            )
        summary[metric] = {
            "min": round(float(np.min(clamped)), 2),
            "max": round(float(np.max(clamped)), 2),
            "mean": round(float(np.mean(clamped)), 2),
            "latest_24h": round(float(clamped[-1]), 2),
            "unit": METRIC_UNITS.get(metric, ""),
            "model_name": model_name,
        }

    # Auxiliary: rain probability (%)
    rain_clf_path = MODELS_DIR / "champion_rain_clf.joblib"
    if rain_clf_path.exists():
        try:
            bundle = joblib.load(rain_clf_path)
            X_in = latest_window.reindex(columns=bundle["feature_cols"]).ffill().bfill().fillna(0.0)
            probs = bundle["model"].predict_proba_positive(X_in) * 100.0
            summary["rain_probability"] = {
                "min": round(float(np.min(probs)), 1),
                "max": round(float(np.max(probs)), 1),
                "mean": round(float(np.mean(probs)), 1),
                "latest_24h": round(float(probs[-1]), 1),
                "unit": "%",
                "model_name": "random_forest_clf",
            }
        except Exception as exc:
            logger.warning("Rain classifier inference failed: %s", exc)
            summary["rain_probability"] = {
                "min": 0.0,
                "max": float(100.0 if summary["precipitation_mm"]["max"] > 0.2 else 10.0),
                "mean": 0.0,
                "latest_24h": 0.0,
                "unit": "%",
                "model_name": "heuristic_fallback",
            }
    else:
        summary["rain_probability"] = {
            "min": 0.0,
            "max": float(100.0 if summary["precipitation_mm"]["max"] > 0.2 else 10.0),
            "mean": 0.0,
            "latest_24h": 0.0,
            "unit": "%",
            "model_name": "heuristic_fallback",
        }

    # Auxiliary: circular wind direction (° and compass)
    wd_sin_path = MODELS_DIR / "champion_wind_dir_sin.joblib"
    wd_cos_path = MODELS_DIR / "champion_wind_dir_cos.joblib"
    if wd_sin_path.exists() and wd_cos_path.exists():
        try:
            bs = joblib.load(wd_sin_path)
            bc = joblib.load(wd_cos_path)
            s_pred = float(bs["model"].predict(latest_window.reindex(columns=bs["feature_cols"]).ffill().bfill().fillna(0.0))[-1])
            c_pred = float(bc["model"].predict(latest_window.reindex(columns=bc["feature_cols"]).ffill().bfill().fillna(0.0))[-1])
            deg = wind_deg_from_sin_cos(s_pred, c_pred)
        except Exception:
            deg = float(last_row.get("wind_direction_deg", 0.0))
    else:
        deg = float(last_row.get("wind_direction_deg", 0.0))

    summary["wind_direction_deg"] = {
        "latest_24h": round(deg, 1),
        "compass": deg_to_compass(deg),
        "unit": "°",
    }

    ledger.log_forecasts(run_id, forecasts)

    clean_latest = {
        k: (v.isoformat() if hasattr(v, "isoformat") else float(v) if isinstance(v, (int, float, np.floating, np.integer)) else str(v))
        for k, v in last_row.items()
        if not str(k).startswith("target_")
    }
    return {
        "latest_features": clean_latest,
        "forecasts": forecasts,
        "forecast_summary": summary,
        "timestamp_utc": datetime.now(tz=timezone.utc).isoformat(),
        "errors": errors,
    }
