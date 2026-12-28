"""Unit tests for multi-source fusion, EPA AQI computation, and feature engineering."""

import numpy as np
import pandas as pd

from src.features.engineering import (
    deg_to_compass,
    engineer_features,
    get_feature_columns,
    split_training_and_inference,
    wind_deg_from_sin_cos,
)
from src.ingestion.fusion import compute_epa_aqi, fuse_live_records


def test_compute_epa_aqi_bounds():
    assert compute_epa_aqi(5.0) <= 50
    assert 150 <= compute_epa_aqi(80.0) <= 200
    assert compute_epa_aqi(350.0) == 500.0
    assert np.isnan(compute_epa_aqi(float("nan")))


def test_fuse_live_records_circular_wind_and_priority():
    ow = {
        "timestamp": "2026-12-28T10:15:00Z",
        "source": "openweather",
        "ow_temperature_c": 20.0,
        "ow_humidity_pct": 50.0,
        "ow_pressure_hpa": 1012.0,
        "ow_wind_speed_ms": 4.0,
        "ow_wind_direction_deg": 350.0,
        "ow_clouds_pct": 10.0,
        "ow_precipitation_mm": 0.0,
    }
    om = {
        "timestamp": "2026-12-28T10:00:00Z",
        "source": "open_meteo",
        "om_temperature_c": 22.0,
        "om_wind_direction_deg": 10.0,
        "om_uv_index": 5.5,
        "om_aqi": 120.0,
    }
    aqicn = {
        "timestamp": "2026-12-28T10:00:00Z",
        "source": "aqicn",
        "aqicn_aqi": 145.0,
        "aqicn_pm2_5": 52.0,
    }
    fused = fuse_live_records(ow, None, aqicn, om)
    assert fused["temperature_c"] == 21.0
    assert fused["aqi"] == 145.0  # AQICN has priority
    assert fused["uv_index"] == 5.5
    # Circular average of 350° and 10° should be near 0° / 360° (not 180°!)
    assert fused["wind_direction_deg"] < 5.0 or fused["wind_direction_deg"] > 355.0


def test_engineer_features_and_target_shift():
    ts = pd.date_range("2026-11-01", periods=72, freq="h", tz="UTC")
    df = pd.DataFrame(
        {
            "timestamp": ts,
            "temperature_c": np.linspace(15, 25, 72),
            "humidity_pct": 55.0,
            "pressure_hpa": 1013.0,
            "wind_speed_ms": 3.0,
            "wind_direction_deg": 90.0,
            "clouds_pct": 20.0,
            "precipitation_mm": 0.0,
            "uv_index": 4.0,
            "aqi": 110.0,
            "pm2_5": 40.0,
            "pm10": 70.0,
            "no2": 20.0,
            "o3": 30.0,
            "so2": 5.0,
            "co": 500.0,
        }
    )
    # Inject a sensor gap to verify imputation
    df.loc[10:12, "temperature_c"] = np.nan
    feat_df = engineer_features(df, add_targets=True, horizon_hours=24)

    assert feat_df["temperature_c"].isna().sum() == 0
    assert feat_df["imputed_fields_count"].sum() >= 3
    labeled, fc_only = split_training_and_inference(feat_df, horizon_hours=24)
    assert len(labeled) == 48
    assert len(fc_only) == 24
    # Confirm exact 24h shift on target_temperature_c
    assert np.isclose(labeled.loc[0, "target_temperature_c"], feat_df.loc[24, "temperature_c"])

    feat_cols = get_feature_columns(feat_df)
    assert not any(c.startswith("target_") for c in feat_cols)
    assert "wind_dir_sin" in feat_cols and "hour_cos" in feat_cols


def test_wind_direction_conversion():
    deg = wind_deg_from_sin_cos(1.0, 0.0)
    assert np.isclose(deg, 90.0)
    assert deg_to_compass(90.0) == "E"
    assert deg_to_compass(355.0) == "N"
