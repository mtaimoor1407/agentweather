"""OpenWeather API client for current weather and air pollution observations."""

from __future__ import annotations

import logging
from datetime import datetime, timezone
from typing import Any, Dict, Optional

from src.config import settings
from src.ingestion.http_session import build_retry_session

logger = logging.getLogger(__name__)

OPENWEATHER_BASE_URL = "https://api.openweathermap.org/data/2.5"


class OpenWeatherClient:
    """Fetches current weather and air pollution from OpenWeather free tier."""

    def __init__(
        self,
        api_key: Optional[str] = None,
        lat: Optional[float] = None,
        lon: Optional[float] = None,
        timeout: int = settings.request_timeout_s,
    ) -> None:
        self.api_key = api_key if api_key is not None else settings.openweather_api_key
        self.lat = lat if lat is not None else settings.latitude
        self.lon = lon if lon is not None else settings.longitude
        self.timeout = timeout
        self.session = build_retry_session()

    def _get(self, endpoint: str, extra_params: Optional[Dict[str, Any]] = None) -> Dict[str, Any]:
        if not self.api_key:
            raise ValueError("OPENWEATHER_API_KEY is not configured.")
        params: Dict[str, Any] = {
            "lat": self.lat,
            "lon": self.lon,
            "appid": self.api_key,
        }
        if extra_params:
            params.update(extra_params)
        url = f"{OPENWEATHER_BASE_URL}/{endpoint}"
        resp = self.session.get(url, params=params, timeout=self.timeout)
        resp.raise_for_status()
        return resp.json()

    def fetch_current_weather(self) -> Optional[Dict[str, Any]]:
        """Return normalized current weather dict, or None on failure."""
        if not self.api_key:
            logger.warning("Skipping OpenWeather weather fetch: OPENWEATHER_API_KEY missing.")
            return None
        try:
            raw = self._get("weather", {"units": "metric"})
            ts = datetime.fromtimestamp(raw["dt"], tz=timezone.utc).replace(
                minute=0, second=0, microsecond=0
            )
            rain_1h = float(raw.get("rain", {}).get("1h", 0.0) or 0.0)
            return {
                "timestamp": ts,
                "source": "openweather",
                "ow_temperature_c": float(raw["main"]["temp"]),
                "ow_humidity_pct": float(raw["main"]["humidity"]),
                "ow_pressure_hpa": float(raw["main"]["pressure"]),
                "ow_wind_speed_ms": float(raw["wind"]["speed"]),
                "ow_wind_direction_deg": float(raw["wind"].get("deg", 0.0)),
                "ow_clouds_pct": float(raw.get("clouds", {}).get("all", 0.0)),
                "ow_precipitation_mm": rain_1h,
            }
        except Exception as exc:
            logger.warning("OpenWeather current weather failed: %s", exc)
            return None

    def fetch_air_pollution(self) -> Optional[Dict[str, Any]]:
        """Return normalized current air pollution dict, or None on failure."""
        if not self.api_key:
            logger.warning("Skipping OpenWeather air pollution fetch: OPENWEATHER_API_KEY missing.")
            return None
        try:
            raw = self._get("air_pollution")
            items = raw.get("list") or []
            if not items:
                return None
            item = items[0]
            comp = item.get("components", {})
            ts = datetime.fromtimestamp(item["dt"], tz=timezone.utc).replace(
                minute=0, second=0, microsecond=0
            )
            return {
                "timestamp": ts,
                "source": "openweather_aq",
                "ow_aqi_scale_1_5": float(item.get("main", {}).get("aqi", float("nan"))),
                "ow_pm2_5": float(comp.get("pm2_5", float("nan"))),
                "ow_pm10": float(comp.get("pm10", float("nan"))),
                "ow_no2": float(comp.get("no2", float("nan"))),
                "ow_o3": float(comp.get("o3", float("nan"))),
                "ow_so2": float(comp.get("so2", float("nan"))),
                "ow_co": float(comp.get("co", float("nan"))),
            }
        except Exception as exc:
            logger.warning("OpenWeather air pollution failed: %s", exc)
            return None
