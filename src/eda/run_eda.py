"""Generate EDA summary stats, correlations, diurnal patterns, and missingness JSONs.

Usage:
    python -m src.eda.run_eda
"""

from __future__ import annotations

import json
import logging

import pandas as pd

from src.config import EDA_DIR, TARGET_METRICS, settings
from src.features.feature_store import FeatureStoreClient

logger = logging.getLogger(__name__)


def run_eda() -> dict:
    store = FeatureStoreClient()
    df = store.read_dataframe(settings.fg_features_name, settings.fg_features_version)
    if df.empty:
        raise RuntimeError("No data in feature store. Run backfill first.")

    EDA_DIR.mkdir(parents=True, exist_ok=True)
    cols = [c for c in TARGET_METRICS if c in df.columns]

    # 1. Summary statistics per metric
    desc = df[cols].describe().round(3).to_dict()

    # 2. Correlation matrix
    corr = df[cols].corr().round(3).to_dict()

    # 3. Diurnal profile (mean by UTC hour)
    df_tmp = df.copy()
    df_tmp["hour"] = pd.to_datetime(df_tmp["timestamp"], utc=True).dt.hour
    diurnal = df_tmp.groupby("hour")[cols].mean().round(3).reset_index().to_dict(orient="records")

    # 4. Data quality summary
    imputed_total = int(df["imputed_fields_count"].sum()) if "imputed_fields_count" in df.columns else 0
    report = {
        "city": settings.city_name,
        "row_count": int(len(df)),
        "start_time": str(df["timestamp"].min()),
        "end_time": str(df["timestamp"].max()),
        "imputed_fields_total": imputed_total,
        "summary_stats": desc,
        "correlation_matrix": corr,
        "diurnal_profile": diurnal,
    }
    out_path = EDA_DIR / "eda_summary.json"
    out_path.write_text(json.dumps(report, indent=2), encoding="utf-8")
    logger.info("Saved EDA summary to %s", out_path)
    return report


def main() -> None:
    logging.basicConfig(level=logging.INFO, format="%(asctime)s %(levelname)s %(name)s: %(message)s")
    run_eda()


if __name__ == "__main__":
    main()
