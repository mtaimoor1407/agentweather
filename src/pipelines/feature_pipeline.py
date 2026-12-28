"""Hourly feature ingestion & LangGraph agent workflow pipeline.

Usage:
    python -m src.pipelines.feature_pipeline
"""

from __future__ import annotations

import logging
from datetime import datetime, timezone

import pandas as pd

from src.agents.graph import run_agent_workflow
from src.config import settings
from src.features.engineering import engineer_features
from src.features.feature_store import FeatureStoreClient
from src.ingestion.aqicn_client import AQICNClient
from src.ingestion.fusion import fuse_live_records
from src.ingestion.open_meteo_client import OpenMeteoClient
from src.ingestion.openweather_client import OpenWeatherClient

logger = logging.getLogger(__name__)


def run_hourly_pipeline(run_agents: bool = True) -> dict:
    ow = OpenWeatherClient()
    aqicn = AQICNClient()
    om = OpenMeteoClient()

    ow_weather = ow.fetch_current_weather()
    ow_aq = ow.fetch_air_pollution()
    aqicn_data = aqicn.fetch_current_aqi()
    om_data = om.fetch_current_hour()

    fused = fuse_live_records(
        openweather_weather=ow_weather,
        openweather_aq=ow_aq,
        aqicn_data=aqicn_data,
        open_meteo_data=om_data,
    )
    logger.info("Fused live observation at %s from sources: %s", fused["timestamp"], fused["sources_available"])

    store = FeatureStoreClient()
    existing = store.read_dataframe(settings.fg_features_name, settings.fg_features_version)

    new_row_df = pd.DataFrame([fused])
    new_row_df["timestamp"] = pd.to_datetime(new_row_df["timestamp"], utc=True)

    # Combine recent tail (72h) so lags, rolling averages, and deltas are accurate
    if not existing.empty:
        tail = existing.sort_values("timestamp").tail(72)
        base_cols = [c for c in tail.columns if not c.startswith("target_")]
        combined = pd.concat([tail[base_cols], new_row_df], ignore_index=True)
    else:
        combined = new_row_df

    featured_window = engineer_features(
        combined,
        add_targets=True,
        horizon_hours=settings.forecast_horizon_hours,
    )
    featured_window["city"] = settings.city_name

    # Keep only the newest row(s) updated in the store
    store.upsert_dataframe(
        featured_window.tail(2),
        name=settings.fg_features_name,
        version=settings.fg_features_version,
        primary_key=["timestamp"],
        event_time="timestamp",
        description=f"Hourly fused weather & AQI features for {settings.city_name}.",
    )

    if not run_agents:
        return {"status": "ingested", "timestamp": str(fused["timestamp"])}

    now_utc = datetime.now(tz=timezone.utc)
    # Run news report once daily at 06:00 UTC (or automatically whenever Alert Agent finds a new alert)
    run_report = now_utc.hour == 6
    state = run_agent_workflow(store=store, run_report=run_report)
    logger.info(
        "Agent workflow complete (run_id=%s, alerts=%d, drift=%s).",
        state.get("run_id"),
        len(state.get("alerts", [])),
        state.get("drift_detected"),
    )
    return state


def main() -> None:
    logging.basicConfig(level=logging.INFO, format="%(asctime)s %(levelname)s %(name)s: %(message)s")
    run_hourly_pipeline(run_agents=True)


if __name__ == "__main__":
    main()
