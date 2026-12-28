"""Centralized configuration for AgentWeather.

All secrets are loaded from environment variables (or local `.env` via python-dotenv).
Never hardcode API keys in source files.
"""

from __future__ import annotations

import os
from dataclasses import dataclass, field
from pathlib import Path
from typing import Dict, List

from dotenv import load_dotenv

load_dotenv()

ROOT_DIR = Path(__file__).resolve().parent.parent
DATA_DIR = ROOT_DIR / "data"
ARTIFACTS_DIR = ROOT_DIR / "artifacts"
MODELS_DIR = ARTIFACTS_DIR / "models"
EDA_DIR = ARTIFACTS_DIR / "eda"
SHAP_DIR = ARTIFACTS_DIR / "shap"

for _d in (DATA_DIR, MODELS_DIR, EDA_DIR, SHAP_DIR):
    _d.mkdir(parents=True, exist_ok=True)


# Canonical weather & air-quality metrics to forecast 24 hours ahead
TARGET_METRICS: List[str] = [
    "aqi",
    "temperature_c",
    "precipitation_mm",
    "humidity_pct",
    "uv_index",
    "wind_speed_ms",
]

# Auxiliary targets for rain probability & circular wind direction
AUX_TARGETS: List[str] = [
    "rain_occurred",
    "wind_dir_sin",
    "wind_dir_cos",
]

ALL_TARGETS: List[str] = TARGET_METRICS + AUX_TARGETS

METRIC_DISPLAY_NAMES: Dict[str, str] = {
    "aqi": "AQI (US EPA)",
    "temperature_c": "Temperature (°C)",
    "precipitation_mm": "Precipitation (mm)",
    "rain_probability": "Rain Probability (%)",
    "humidity_pct": "Humidity (%)",
    "uv_index": "UV Index",
    "wind_speed_ms": "Wind Speed (m/s)",
    "wind_direction_deg": "Wind Direction (°)",
}

METRIC_UNITS: Dict[str, str] = {
    "aqi": "AQI",
    "temperature_c": "°C",
    "precipitation_mm": "mm",
    "rain_probability": "%",
    "humidity_pct": "%",
    "uv_index": "UV",
    "wind_speed_ms": "m/s",
    "wind_direction_deg": "°",
}


@dataclass(frozen=True)
class Settings:
    # Location
    city_name: str = field(default_factory=lambda: os.getenv("CITY_NAME", "Lahore"))
    latitude: float = field(default_factory=lambda: float(os.getenv("LATITUDE", "31.5204")))
    longitude: float = field(default_factory=lambda: float(os.getenv("LONGITUDE", "74.3587")))
    timezone: str = field(default_factory=lambda: os.getenv("TIMEZONE", "Asia/Karachi"))

    # HTTP
    request_timeout_s: int = 15

    # External API keys
    openweather_api_key: str = field(default_factory=lambda: os.getenv("OPENWEATHER_API_KEY", ""))
    aqicn_api_token: str = field(default_factory=lambda: os.getenv("AQICN_API_TOKEN", ""))

    # Hopsworks
    hopsworks_api_key: str = field(default_factory=lambda: os.getenv("HOPSWORKS_API_KEY", ""))
    hopsworks_project: str = field(default_factory=lambda: os.getenv("HOPSWORKS_PROJECT", ""))
    hopsworks_host: str = field(default_factory=lambda: os.getenv("HOPSWORKS_HOST", "c.app.hopsworks.ai"))

    # LLM (Groq)
    groq_api_key: str = field(default_factory=lambda: os.getenv("GROQ_API_KEY", ""))
    groq_model: str = field(default_factory=lambda: os.getenv("GROQ_MODEL", "openai/gpt-oss-20b"))

    # GitHub Actions retraining dispatch
    github_repository: str = field(default_factory=lambda: os.getenv("GITHUB_REPOSITORY", ""))
    github_actions_token: str = field(default_factory=lambda: os.getenv("GITHUB_ACTIONS_TOKEN", ""))

    # Feature store table names & versions
    fg_features_name: str = "agentweather_features"
    fg_features_version: int = 1
    fg_forecast_ledger_name: str = "agentweather_forecast_ledger"
    fg_forecast_ledger_version: int = 1
    fg_agent_calls_name: str = "agentweather_agent_calls"
    fg_agent_calls_version: int = 1
    fg_agent_failures_name: str = "agentweather_agent_failures"
    fg_agent_failures_version: int = 1
    fg_drift_log_name: str = "agentweather_drift_log"
    fg_drift_log_version: int = 1

    # Forecasting & drift thresholds
    forecast_horizon_hours: int = 24
    backfill_days: int = 180
    data_drift_psi_threshold: float = 0.25
    data_drift_ks_alpha: float = 0.01
    model_drift_mae_ratio_threshold: float = 1.35

    @property
    def has_hopsworks(self) -> bool:
        return bool(self.hopsworks_api_key and self.hopsworks_project)

    @property
    def has_openweather(self) -> bool:
        return bool(self.openweather_api_key)

    @property
    def has_aqicn(self) -> bool:
        return bool(self.aqicn_api_token)

    @property
    def has_groq(self) -> bool:
        return bool(self.groq_api_key)

    @property
    def has_github_dispatch(self) -> bool:
        return bool(self.github_repository and self.github_actions_token)


settings = Settings()
