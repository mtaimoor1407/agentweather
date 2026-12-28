"""Feature engineering and documented missing-value imputation for AgentWeather.

Imputation Strategy:
1. Ensure a complete hourly UTC index with no skipped hours (reindex).
2. Continuous meteorological & pollutant variables:
   - Step A: Time-based linear interpolation for gaps <= 6 hours (captures smooth physical evolution).
   - Step B: Forward-fill up to 6 additional hours (sensor outage persistence).
   - Step C: Diurnal (hour-of-day) median fill for longer gaps, then global median fallback.
3. Precipitation (`precipitation_mm`):
   - Interpolate up to 2 hours, then fill remaining missing with 0.0 (non-rain default).
4. UV Index (`uv_index`):
   - Diurnal (hour-of-day) median fill so nighttime hours remain 0.0 rather than leaking daytime values.
5. Track `imputed_fields_count` per row so the dashboard & Drift Agent can monitor sensor health.
"""

from __future__ import annotations

import math
from typing import List, Tuple

import numpy as np
import pandas as pd

from src.config import TARGET_METRICS

BASE_NUMERIC_COLS: List[str] = [
    "temperature_c",
    "humidity_pct",
    "pressure_hpa",
    "wind_speed_ms",
    "wind_direction_deg",
    "clouds_pct",
    "precipitation_mm",
    "uv_index",
    "aqi",
    "pm2_5",
    "pm10",
    "no2",
    "o3",
    "so2",
    "co",
]


def _reindex_hourly(df: pd.DataFrame) -> pd.DataFrame:
    out = df.copy()
    out["timestamp"] = pd.to_datetime(out["timestamp"], utc=True).dt.floor("h")
    out = out.sort_values("timestamp").drop_duplicates(subset=["timestamp"], keep="last")
    if len(out) <= 1:
        return out.reset_index(drop=True)
    full_idx = pd.date_range(out["timestamp"].min(), out["timestamp"].max(), freq="h", tz="UTC")
    out = out.set_index("timestamp").reindex(full_idx)
    out.index.name = "timestamp"
    return out.reset_index()


def impute_missing_values(df: pd.DataFrame) -> pd.DataFrame:
    """Apply the documented multi-stage imputation strategy."""
    out = _reindex_hourly(df)

    for col in BASE_NUMERIC_COLS:
        if col not in out.columns:
            out[col] = np.nan
        out[col] = pd.to_numeric(out[col], errors="coerce")

    # Count raw missing fields per row before imputation
    present_cols = [c for c in BASE_NUMERIC_COLS if c in out.columns]
    out["imputed_fields_count"] = out[present_cols].isna().sum(axis=1).astype(int)

    hours = out["timestamp"].dt.hour
    out_indexed = out.set_index("timestamp")

    for col in present_cols:
        series = out_indexed[col]
        if col == "precipitation_mm":
            series = series.interpolate(method="time", limit=2).fillna(0.0)
            series = series.clip(lower=0.0)
        elif col == "uv_index":
            # Respect diurnal solar cycle
            diurnal_med = series.groupby(hours.values).transform("median")
            series = series.fillna(diurnal_med).fillna(0.0).clip(lower=0.0)
        else:
            series = series.interpolate(method="time", limit=6, limit_area="inside")
            series = series.ffill(limit=6).bfill(limit=3)
            diurnal_med = series.groupby(hours.values).transform("median")
            series = series.fillna(diurnal_med)
            if series.isna().any():
                fallback = float(series.median()) if pd.notna(series.median()) else 0.0
                series = series.fillna(fallback)
        out_indexed[col] = series

    out = out_indexed.reset_index()

    # Physical bounds clamping
    out["humidity_pct"] = out["humidity_pct"].clip(0.0, 100.0)
    out["clouds_pct"] = out["clouds_pct"].clip(0.0, 100.0)
    out["wind_speed_ms"] = out["wind_speed_ms"].clip(lower=0.0)
    out["wind_direction_deg"] = out["wind_direction_deg"] % 360.0
    out["aqi"] = out["aqi"].clip(0.0, 500.0)
    if "sources_available" in out.columns:
        out["sources_available"] = out["sources_available"].fillna("imputed")
    else:
        out["sources_available"] = "open_meteo"

    return out


def engineer_features(
    df: pd.DataFrame,
    add_targets: bool = True,
    horizon_hours: int = 24,
) -> pd.DataFrame:
    """Impute raw observations, add temporal/derived/lag features, and optionally shift targets."""
    out = impute_missing_values(df)

    # Time-based & cyclical features
    ts = out["timestamp"]
    out["hour"] = ts.dt.hour.astype(int)
    out["day_of_week"] = ts.dt.dayofweek.astype(int)
    out["month"] = ts.dt.month.astype(int)
    out["is_weekend"] = (out["day_of_week"] >= 5).astype(int)
    out["is_daytime"] = ((out["hour"] >= 6) & (out["hour"] <= 18)).astype(int)

    out["hour_sin"] = np.sin(2.0 * math.pi * out["hour"] / 24.0)
    out["hour_cos"] = np.cos(2.0 * math.pi * out["hour"] / 24.0)
    out["dow_sin"] = np.sin(2.0 * math.pi * out["day_of_week"] / 7.0)
    out["dow_cos"] = np.cos(2.0 * math.pi * out["day_of_week"] / 7.0)
    out["month_sin"] = np.sin(2.0 * math.pi * out["month"] / 12.0)
    out["month_cos"] = np.cos(2.0 * math.pi * out["month"] / 12.0)

    # Circular wind direction decomposition
    wd_rad = np.deg2rad(out["wind_direction_deg"])
    out["wind_dir_sin"] = np.sin(wd_rad)
    out["wind_dir_cos"] = np.cos(wd_rad)

    # Domain-specific derived features
    out["rain_occurred"] = (out["precipitation_mm"] > 0.1).astype(float)
    out["pm_ratio"] = out["pm2_5"] / (out["pm10"] + 1.0)
    # Approximate dew point (°C) using simple Magnus approximation
    rh_frac = (out["humidity_pct"].clip(1.0, 100.0)) / 100.0
    alpha = (17.27 * out["temperature_c"]) / (237.7 + out["temperature_c"]) + np.log(rh_frac)
    out["dew_point_c"] = (237.7 * alpha) / (17.27 - alpha)
    # Heat-stress proxy (simplified Steadman / Thom discomfort index)
    out["discomfort_index"] = out["temperature_c"] - 0.55 * (1.0 - rh_frac) * (out["temperature_c"] - 14.5)

    # Lags, rolling statistics, and rates of change for core target metrics
    for col in TARGET_METRICS:
        out[f"{col}_lag_1h"] = out[col].shift(1)
        out[f"{col}_lag_6h"] = out[col].shift(6)
        out[f"{col}_lag_24h"] = out[col].shift(24)
        out[f"{col}_roll_mean_6h"] = out[col].rolling(6, min_periods=1).mean()
        out[f"{col}_roll_mean_24h"] = out[col].rolling(24, min_periods=1).mean()
        out[f"{col}_roll_std_24h"] = out[col].rolling(24, min_periods=1).std().fillna(0.0)
        out[f"{col}_delta_1h"] = out[col].diff(1).fillna(0.0)
        out[f"{col}_delta_3h"] = out[col].diff(3).fillna(0.0)

    # Fill leading lag NaNs with current value so no training rows silently break on short windows
    lag_cols = [c for c in out.columns if "_lag_" in c]
    for col in lag_cols:
        base_col = col.split("_lag_")[0]
        out[col] = out[col].fillna(out[base_col])

    if add_targets:
        for col in TARGET_METRICS:
            out[f"target_{col}"] = out[col].shift(-horizon_hours)
        out["target_rain_occurred"] = out["rain_occurred"].shift(-horizon_hours)
        out["target_wind_dir_sin"] = out["wind_dir_sin"].shift(-horizon_hours)
        out["target_wind_dir_cos"] = out["wind_dir_cos"].shift(-horizon_hours)

    return out.reset_index(drop=True)


def get_feature_columns(df: pd.DataFrame) -> List[str]:
    """Return numeric model input feature columns (excluding timestamp, metadata, and targets)."""
    excluded_prefixes = ("target_", "ow_", "om_", "aqicn_")
    excluded_exact = {"timestamp", "sources_available", "event_id", "city"}
    cols: List[str] = []
    for col in df.columns:
        if col in excluded_exact or col.startswith(excluded_prefixes):
            continue
        if pd.api.types.is_numeric_dtype(df[col]):
            cols.append(col)
    return cols


def split_training_and_inference(
    df: pd.DataFrame,
    horizon_hours: int = 24,
) -> Tuple[pd.DataFrame, pd.DataFrame]:
    """Split engineered dataset into labeled training rows and newest forecast-only rows."""
    target_cols = [f"target_{m}" for m in TARGET_METRICS]
    labeled = df.dropna(subset=target_cols).reset_index(drop=True)
    forecast_only = df.tail(horizon_hours).reset_index(drop=True)
    return labeled, forecast_only


def wind_deg_from_sin_cos(sin_val: float, cos_val: float) -> float:
    """Reconstruct wind direction in degrees [0, 360) from sin/cos predictions."""
    return float((math.degrees(math.atan2(sin_val, cos_val)) + 360.0) % 360.0)


def deg_to_compass(deg: float) -> str:
    """Convert bearing degrees [0, 360) to 8-point compass direction."""
    dirs = ["N", "NE", "E", "SE", "S", "SW", "W", "NW"]
    idx = int(((deg % 360.0) + 22.5) // 45) % 8
    return dirs[idx]
