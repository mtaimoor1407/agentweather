"""Open-Meteo API client for live UV/weather and free historical backfill.

OpenWeather's free tier does not provide historical archives or UV index without a
paid One Call 3.0 subscription. Open-Meteo supplies free, keyless hourly weather
and air-quality archives that align cleanly with OpenWeather and AQICN.
"""

from __future__ import annotations

import logging
from datetime import date, datetime, timedelta, timezone
from typing import Any, Dict, Optional

import pandas as pd

from src.config import settings
from src.ingestion.http_session import build_retry_session

logger = logging.getLogger(__name__)

FORECAST_WEATHER_URL = "https://api.open-meteo.com/v1/forecast"
ARCHIVE_WEATHER_URL = "https://archive-api.open-meteo.com/v1/archive"
AIR_QUALITY_URL = "https://air-quality-api.open-meteo.com/v1/air-quality"

HOURLY_WEATHER_VARS = [
    "temperature_2m",
    "relative_humidity_2m",
    "precipitation",
    "surface_pressure",
    "cloud_cover",
    "wind_speed_10m",
    "wind_direction_10m",
    "uv_index",
]

HOURLY_AQ_VARS = [
    "us_aqi",
    "pm2_5",
    "pm10",
    "nitrogen_dioxide",
    "ozone",
    "sulphur_dioxide",
    "carbon_monoxide",
]


class OpenMeteoClient:
    """Fetches hourly weather, UV index, and air quality from Open-Meteo."""

    def __init__(
        self,
        lat: Optional[float] = None,
        lon: Optional[float] = None,
        timeout: int = settings.request_timeout_s,
    ) -> None:
        self.lat = lat if lat is not None else settings.latitude
        self.lon = lon if lon is not None else settings.longitude
        self.timeout = timeout
        self.session = build_retry_session()

    def fetch_current_hour(self) -> Optional[Dict[str, Any]]:
        """Fetch the latest hourly weather (incl. UV index) and air quality."""
        try:
            now_utc = datetime.now(tz=timezone.utc).replace(minute=0, second=0, microsecond=0)
            start_d = (now_utc - timedelta(hours=3)).date().isoformat()
            end_d = now_utc.date().isoformat()

            df_w = self._fetch_hourly_df(
                FORECAST_WEATHER_URL,
                HOURLY_WEATHER_VARS,
                start_d,
                end_d,
                extra={"wind_speed_unit": "ms"},
            )
            df_aq = self._fetch_hourly_df(AIR_QUALITY_URL, HOURLY_AQ_VARS, start_d, end_d)

            merged = df_w.merge(df_aq, on="timestamp", how="outer").sort_values("timestamp")
            # Select latest row at or before current UTC hour
            past = merged[merged["timestamp"] <= now_utc]
            row = past.iloc[-1] if not past.empty else merged.iloc[-1]

            return {
                "timestamp": pd.Timestamp(row["timestamp"]).to_pydatetime(),
                "source": "open_meteo",
                "om_temperature_c": float(row.get("temperature_2m", float("nan"))),
                "om_humidity_pct": float(row.get("relative_humidity_2m", float("nan"))),
                "om_precipitation_mm": float(row.get("precipitation", float("nan"))),
                "om_pressure_hpa": float(row.get("surface_pressure", float("nan"))),
                "om_clouds_pct": float(row.get("cloud_cover", float("nan"))),
                "om_wind_speed_ms": float(row.get("wind_speed_10m", float("nan"))),
                "om_wind_direction_deg": float(row.get("wind_direction_10m", float("nan"))),
                "om_uv_index": float(row.get("uv_index", float("nan"))),
                "om_aqi": float(row.get("us_aqi", float("nan"))),
                "om_pm2_5": float(row.get("pm2_5", float("nan"))),
                "om_pm10": float(row.get("pm10", float("nan"))),
                "om_no2": float(row.get("nitrogen_dioxide", float("nan"))),
                "om_o3": float(row.get("ozone", float("nan"))),
                "om_so2": float(row.get("sulphur_dioxide", float("nan"))),
                "om_co": float(row.get("carbon_monoxide", float("nan"))),
            }
        except Exception as exc:
            logger.warning("Open-Meteo live fetch failed: %s", exc)
            return None

    def fetch_historical(self, start_date: date, end_date: date) -> pd.DataFrame:
        """Backfill hourly weather + air quality between start_date and end_date (inclusive)."""
        start_iso = start_date.isoformat()
        end_iso = end_date.isoformat()
        logger.info("Fetching Open-Meteo archive from %s to %s", start_iso, end_iso)

        # Open-Meteo archive API may lag 2-5 days behind today; forecast API covers recent days.
        cutoff = date.today() - timedelta(days=5)
        weather_frames = []
        if start_date <= cutoff:
            arch_end = min(end_date, cutoff)
            weather_frames.append(
                self._fetch_hourly_df(
                    ARCHIVE_WEATHER_URL,
                    [v for v in HOURLY_WEATHER_VARS if v != "uv_index"],
                    start_date.isoformat(),
                    arch_end.isoformat(),
                    extra={"wind_speed_unit": "ms"},
                )
            )
            # Pull uv_index for historical window from the forecast/archive UV endpoint via past_days/dates
            try:
                uv_df = self._fetch_hourly_df(
                    FORECAST_WEATHER_URL,
                    ["uv_index"],
                    start_date.isoformat(),
                    min(end_date, date.today()).isoformat(),
                )
                weather_frames[-1] = weather_frames[-1].merge(uv_df, on="timestamp", how="left")
            except Exception as exc:
                logger.warning("Open-Meteo historical UV fetch partial fallback: %s", exc)
                weather_frames[-1]["uv_index"] = float("nan")

        if end_date > cutoff:
            recent_start = max(start_date, cutoff + timedelta(days=1))
            weather_frames.append(
                self._fetch_hourly_df(
                    FORECAST_WEATHER_URL,
                    HOURLY_WEATHER_VARS,
                    recent_start.isoformat(),
                    end_date.isoformat(),
                    extra={"wind_speed_unit": "ms"},
                )
            )

        df_weather = pd.concat(weather_frames, ignore_index=True).drop_duplicates(
            subset=["timestamp"], keep="last"
        )
        df_aq = self._fetch_hourly_df(AIR_QUALITY_URL, HOURLY_AQ_VARS, start_iso, end_iso)

        df = df_weather.merge(df_aq, on="timestamp", how="outer").sort_values("timestamp")
        df = df.rename(
            columns={
                "temperature_2m": "om_temperature_c",
                "relative_humidity_2m": "om_humidity_pct",
                "precipitation": "om_precipitation_mm",
                "surface_pressure": "om_pressure_hpa",
                "cloud_cover": "om_clouds_pct",
                "wind_speed_10m": "om_wind_speed_ms",
                "wind_direction_10m": "om_wind_direction_deg",
                "uv_index": "om_uv_index",
                "us_aqi": "om_aqi",
                "pm2_5": "om_pm2_5",
                "pm10": "om_pm10",
                "nitrogen_dioxide": "om_no2",
                "ozone": "om_o3",
                "sulphur_dioxide": "om_so2",
                "carbon_monoxide": "om_co",
            }
        )
        return df.reset_index(drop=True)

    def _fetch_hourly_df(
        self,
        url: str,
        hourly_vars: list[str],
        start_date: str,
        end_date: str,
        extra: Optional[Dict[str, Any]] = None,
    ) -> pd.DataFrame:
        params: Dict[str, Any] = {
            "latitude": self.lat,
            "longitude": self.lon,
            "hourly": ",".join(hourly_vars),
            "start_date": start_date,
            "end_date": end_date,
            "timezone": "UTC",
        }
        if extra:
            params.update(extra)
        resp = self.session.get(url, params=params, timeout=self.timeout * 2)
        resp.raise_for_status()
        data = resp.json()
        hourly = data.get("hourly", {})
        if not hourly or "time" not in hourly:
            return pd.DataFrame(columns=["timestamp"] + hourly_vars)
        df = pd.DataFrame(hourly)
        df["timestamp"] = pd.to_datetime(df.pop("time"), utc=True)
        return df
