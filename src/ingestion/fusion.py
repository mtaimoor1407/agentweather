"""Multi-source fusion, time-alignment, and US EPA AQI calculation.

Fusion Strategy (documented for reproducibility and report):
- All timestamps are floored to the UTC top-of-hour (`timestamp`).
- Weather variables (temperature, humidity, pressure, wind speed, clouds, rain):
  weighted/simple mean across available live sources (OpenWeather, Open-Meteo, AQICN station).
- Wind direction: circular mean via sin/cos decomposition to avoid 0°/360° wraparound errors.
- UV Index: Open-Meteo primary (since OpenWeather free tier omits UV).
- AQI: Priority AQICN station US EPA AQI -> Open-Meteo US EPA AQI -> computed from PM2.5/PM10.
- Raw source-specific features are retained alongside fused canonical columns for transparency.
"""

from __future__ import annotations

import math
from typing import Any, Dict, Iterable, List, Optional

import numpy as np
import pandas as pd


# US EPA PM2.5 (24h µg/m³) & PM10 breakpoints for AQI fallback computation
_PM25_BREAKPOINTS = [
    (0.0, 9.0, 0, 50),
    (9.1, 35.4, 51, 100),
    (35.5, 55.4, 101, 150),
    (55.5, 125.4, 151, 200),
    (125.5, 225.4, 201, 300),
    (225.5, 325.4, 301, 500),
]

_PM10_BREAKPOINTS = [
    (0.0, 54.0, 0, 50),
    (55.0, 154.0, 51, 100),
    (155.0, 254.0, 101, 150),
    (255.0, 354.0, 151, 200),
    (355.0, 424.0, 201, 300),
    (425.0, 604.0, 301, 500),
]


def _linear_aqi(conc: float, breakpoints: List[tuple]) -> float:
    if conc is None or not np.isfinite(conc) or conc < 0:
        return float("nan")
    for c_low, c_high, i_low, i_high in breakpoints:
        if c_low <= conc <= c_high:
            return ((i_high - i_low) / (c_high - c_low)) * (conc - c_low) + i_low
    return 500.0


def compute_epa_aqi(pm2_5: float, pm10: float = float("nan")) -> float:
    """Compute US EPA AQI as max(sub-index PM2.5, sub-index PM10)."""
    candidates = [
        _linear_aqi(pm2_5, _PM25_BREAKPOINTS),
        _linear_aqi(pm10, _PM10_BREAKPOINTS),
    ]
    valid = [c for c in candidates if np.isfinite(c)]
    return float(round(max(valid), 1)) if valid else float("nan")


def _safe_mean(values: Iterable[Any]) -> float:
    nums = [float(v) for v in values if v is not None and pd.notna(v) and np.isfinite(float(v))]
    return float(np.mean(nums)) if nums else float("nan")


def _circular_mean_deg(angles_deg: Iterable[Any]) -> float:
    nums = [float(a) for a in angles_deg if a is not None and pd.notna(a) and np.isfinite(float(a))]
    if not nums:
        return float("nan")
    rads = [math.radians(a) for a in nums]
    sin_mean = float(np.mean([math.sin(r) for r in rads]))
    cos_mean = float(np.mean([math.cos(r) for r in rads]))
    angle = math.degrees(math.atan2(sin_mean, cos_mean))
    return (angle + 360.0) % 360.0


def fuse_live_records(
    openweather_weather: Optional[Dict[str, Any]] = None,
    openweather_aq: Optional[Dict[str, Any]] = None,
    aqicn_data: Optional[Dict[str, Any]] = None,
    open_meteo_data: Optional[Dict[str, Any]] = None,
) -> Dict[str, Any]:
    """Fuse current observations from all available sources into one hourly record."""
    merged: Dict[str, Any] = {}
    timestamps = []
    sources_present = []

    for rec in (openweather_weather, openweather_aq, aqicn_data, open_meteo_data):
        if not rec:
            continue
        ts = pd.to_datetime(rec["timestamp"], utc=True).floor("h")
        timestamps.append(ts)
        if "source" in rec:
            sources_present.append(rec["source"])
        for k, v in rec.items():
            if k not in ("timestamp", "source"):
                merged[k] = v

    if not timestamps:
        raise RuntimeError("All weather and air-quality data sources failed; no record to fuse.")

    merged["timestamp"] = max(timestamps)
    merged["sources_available"] = ",".join(sorted(set(sources_present)))

    return _apply_fusion_rules_row(merged)


def _apply_fusion_rules_row(row: Dict[str, Any]) -> Dict[str, Any]:
    """Compute canonical fused columns from source-specific fields."""
    row["temperature_c"] = _safe_mean(
        [row.get("ow_temperature_c"), row.get("om_temperature_c"), row.get("aqicn_temperature_c")]
    )
    row["humidity_pct"] = _safe_mean(
        [row.get("ow_humidity_pct"), row.get("om_humidity_pct"), row.get("aqicn_humidity_pct")]
    )
    row["pressure_hpa"] = _safe_mean(
        [row.get("ow_pressure_hpa"), row.get("om_pressure_hpa"), row.get("aqicn_pressure_hpa")]
    )
    row["wind_speed_ms"] = _safe_mean(
        [row.get("ow_wind_speed_ms"), row.get("om_wind_speed_ms"), row.get("aqicn_wind_speed_ms")]
    )
    row["wind_direction_deg"] = _circular_mean_deg(
        [row.get("ow_wind_direction_deg"), row.get("om_wind_direction_deg")]
    )
    row["clouds_pct"] = _safe_mean([row.get("ow_clouds_pct"), row.get("om_clouds_pct")])
    row["precipitation_mm"] = _safe_mean([row.get("ow_precipitation_mm"), row.get("om_precipitation_mm")])
    row["uv_index"] = _safe_mean([row.get("om_uv_index")])

    # Pollutants (averaged across available sensors)
    row["pm2_5"] = _safe_mean([row.get("aqicn_pm2_5"), row.get("om_pm2_5"), row.get("ow_pm2_5")])
    row["pm10"] = _safe_mean([row.get("aqicn_pm10"), row.get("om_pm10"), row.get("ow_pm10")])
    row["no2"] = _safe_mean([row.get("aqicn_no2"), row.get("om_no2"), row.get("ow_no2")])
    row["o3"] = _safe_mean([row.get("aqicn_o3"), row.get("om_o3"), row.get("ow_o3")])
    row["so2"] = _safe_mean([row.get("aqicn_so2"), row.get("om_so2"), row.get("ow_so2")])
    row["co"] = _safe_mean([row.get("aqicn_co"), row.get("om_co"), row.get("ow_co")])

    # AQI priority: AQICN station -> Open-Meteo US AQI -> EPA formula fallback
    aqi_val = float("nan")
    for key in ("aqicn_aqi", "om_aqi"):
        cand = row.get(key)
        if cand is not None and pd.notna(cand) and np.isfinite(float(cand)):
            aqi_val = float(cand)
            break
    if not np.isfinite(aqi_val):
        aqi_val = compute_epa_aqi(row["pm2_5"], row["pm10"])
    row["aqi"] = aqi_val

    return row


def fuse_dataframe(df: pd.DataFrame) -> pd.DataFrame:
    """Vectorized fusion for historical DataFrames (primarily Open-Meteo + optional sources)."""
    out = df.copy()
    out["timestamp"] = pd.to_datetime(out["timestamp"], utc=True).dt.floor("h")

    def _row_mean(cols: List[str]) -> pd.Series:
        present = [c for c in cols if c in out.columns]
        if not present:
            return pd.Series(np.nan, index=out.index)
        return out[present].mean(axis=1, skipna=True)

    out["temperature_c"] = _row_mean(["ow_temperature_c", "om_temperature_c", "aqicn_temperature_c"])
    out["humidity_pct"] = _row_mean(["ow_humidity_pct", "om_humidity_pct", "aqicn_humidity_pct"])
    out["pressure_hpa"] = _row_mean(["ow_pressure_hpa", "om_pressure_hpa", "aqicn_pressure_hpa"])
    out["wind_speed_ms"] = _row_mean(["ow_wind_speed_ms", "om_wind_speed_ms", "aqicn_wind_speed_ms"])
    out["clouds_pct"] = _row_mean(["ow_clouds_pct", "om_clouds_pct"])
    out["precipitation_mm"] = _row_mean(["ow_precipitation_mm", "om_precipitation_mm"])
    out["uv_index"] = _row_mean(["om_uv_index"])

    # Circular wind direction fusion
    wd_cols = [c for c in ["ow_wind_direction_deg", "om_wind_direction_deg"] if c in out.columns]
    if wd_cols:
        rads = np.deg2rad(out[wd_cols].astype(float))
        sin_m = np.nanmean(np.sin(rads), axis=1)
        cos_m = np.nanmean(np.cos(rads), axis=1)
        out["wind_direction_deg"] = (np.rad2deg(np.arctan2(sin_m, cos_m)) + 360.0) % 360.0
    else:
        out["wind_direction_deg"] = np.nan

    for pol in ("pm2_5", "pm10", "no2", "o3", "so2", "co"):
        out[pol] = _row_mean([f"aqicn_{pol}", f"om_{pol}", f"ow_{pol}"])

    # AQI priority
    aqi_series = pd.Series(np.nan, index=out.index, dtype=float)
    for col in ("aqicn_aqi", "om_aqi"):
        if col in out.columns:
            aqi_series = aqi_series.fillna(out[col].astype(float))
    missing_mask = aqi_series.isna()
    if missing_mask.any():
        aqi_series.loc[missing_mask] = [
            compute_epa_aqi(p25, p10)
            for p25, p10 in zip(out.loc[missing_mask, "pm2_5"], out.loc[missing_mask, "pm10"])
        ]
    out["aqi"] = aqi_series
    if "sources_available" not in out.columns:
        out["sources_available"] = "open_meteo"

    return out.sort_values("timestamp").drop_duplicates(subset=["timestamp"], keep="last").reset_index(drop=True)
