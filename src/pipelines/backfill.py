"""Historical data backfill pipeline using Open-Meteo weather & air-quality archives.

Usage:
    python -m src.pipelines.backfill --days 180
"""

from __future__ import annotations

import argparse
import logging
from datetime import date, timedelta

from src.config import settings
from src.features.engineering import engineer_features
from src.features.feature_store import FeatureStoreClient
from src.ingestion.fusion import fuse_dataframe
from src.ingestion.open_meteo_client import OpenMeteoClient

logger = logging.getLogger(__name__)


def run_backfill(days: int = settings.backfill_days) -> int:
    end_date = date.today()
    start_date = end_date - timedelta(days=days)
    logger.info("Starting historical backfill for %s (%s to %s)", settings.city_name, start_date, end_date)

    om_client = OpenMeteoClient()
    raw_df = om_client.fetch_historical(start_date=start_date, end_date=end_date)
    if raw_df.empty:
        raise RuntimeError("Historical backfill returned no data from Open-Meteo.")

    fused_df = fuse_dataframe(raw_df)
    featured_df = engineer_features(
        fused_df,
        add_targets=True,
        horizon_hours=settings.forecast_horizon_hours,
    )
    featured_df["city"] = settings.city_name

    store = FeatureStoreClient()
    store.upsert_dataframe(
        featured_df,
        name=settings.fg_features_name,
        version=settings.fg_features_version,
        primary_key=["timestamp"],
        event_time="timestamp",
        description=f"Hourly fused weather & AQI features for {settings.city_name}.",
    )
    logger.info("Backfill complete: stored %d hourly feature rows.", len(featured_df))
    return len(featured_df)


def main() -> None:
    logging.basicConfig(level=logging.INFO, format="%(asctime)s %(levelname)s %(name)s: %(message)s")
    parser = argparse.ArgumentParser(description="Backfill historical weather & AQI features.")
    parser.add_argument("--days", type=int, default=settings.backfill_days, help="Number of past days to fetch.")
    args = parser.parse_args()
    run_backfill(days=args.days)


if __name__ == "__main__":
    main()
