"""AQICN (World Air Quality Index) API client for station-level AQI observations."""

from __future__ import annotations

import logging
from datetime import datetime, timezone
from typing import Any, Dict, Optional

from src.config import settings
from src.ingestion.http_session import build_retry_session

logger = logging.getLogger(__name__)

AQICN_BASE_URL = "https://api.waqi.info/feed"


class AQICNClient:
    """Fetches nearest monitoring station AQI and pollutants from AQICN."""

    def __init__(
        self,
        token: Optional[str] = None,
        lat: Optional[float] = None,
        lon: Optional[float] = None,
        timeout: int = settings.request_timeout_s,
    ) -> None:
        self.token = token if token is not None else settings.aqicn_api_token
        self.lat = lat if lat is not None else settings.latitude
        self.lon = lon if lon is not None else settings.longitude
        self.timeout = timeout
        self.session = build_retry_session()

    def fetch_current_aqi(self) -> Optional[Dict[str, Any]]:
        """Return normalized AQICN observation dict, or None if unavailable."""
        if not self.token:
            logger.warning("Skipping AQICN fetch: AQICN_API_TOKEN missing.")
            return None
        try:
            url = f"{AQICN_BASE_URL}/geo:{self.lat};{self.lon}/"
            resp = self.session.get(url, params={"token": self.token}, timeout=self.timeout)
            resp.raise_for_status()
            payload = resp.json()
            if payload.get("status") != "ok":
                logger.warning("AQICN returned non-ok status: %s", payload.get("data"))
                return None

            data: Dict[str, Any] = payload["data"]
            iaqi: Dict[str, Any] = data.get("iaqi", {})

            unix_ts = data.get("time", {}).get("v")
            if unix_ts is not None:
                ts = datetime.fromtimestamp(unix_ts, tz=timezone.utc).replace(
                    minute=0, second=0, microsecond=0
                )
            else:
                ts = datetime.now(tz=timezone.utc).replace(minute=0, second=0, microsecond=0)

            def _val(key: str) -> float:
                v = iaqi.get(key, {}).get("v")
                try:
                    return float(v) if v is not None else float("nan")
                except (TypeError, ValueError):
                    return float("nan")

            aqi_raw = data.get("aqi")
            aqi_val = float(aqi_raw) if isinstance(aqi_raw, (int, float)) else float("nan")

            return {
                "timestamp": ts,
                "source": "aqicn",
                "aqicn_aqi": aqi_val,
                "aqicn_pm2_5": _val("pm25"),
                "aqicn_pm10": _val("pm10"),
                "aqicn_no2": _val("no2"),
                "aqicn_o3": _val("o3"),
                "aqicn_so2": _val("so2"),
                "aqicn_co": _val("co"),
                "aqicn_temperature_c": _val("t"),
                "aqicn_humidity_pct": _val("h"),
                "aqicn_wind_speed_ms": _val("w"),
                "aqicn_pressure_hpa": _val("p"),
            }
        except Exception as exc:
            logger.warning("AQICN fetch failed: %s", exc)
            return None
