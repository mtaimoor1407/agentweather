"""Daily & drift-triggered model training, evaluation, comparison, and SHAP pipeline.

Trains and evaluates 4 model families against a naive 24h-ago persistence baseline:
  1. Naive 24h Persistence (baseline)
  2. SARIMAX (statistical time-series)
  3. Ridge Regression (classical linear ML)
  4. Random Forest Regressor (classical tree ensemble; also powers SHAP TreeExplainer)
  5. PyTorch LSTM (deep learning sequence model)

Only promotes & replaces the stored champion model when the new model strictly
improves validation RMSE.

Usage:
    python -m src.pipelines.training_pipeline
"""

from __future__ import annotations

import argparse
import json
import logging
from datetime import datetime, timezone
from typing import Any, Dict, List

import joblib
import pandas as pd

from src.config import MODELS_DIR, TARGET_METRICS, settings
from src.features.engineering import get_feature_columns, split_training_and_inference
from src.features.feature_store import FeatureStoreClient
from src.models.baselines import Naive24hBaseline
from src.models.classical import (
    SafeClassifierWrapper,
    build_rain_classifier,
    build_random_forest_model,
    build_ridge_model,
)
from src.models.deep_learning import LSTMForecaster
from src.models.evaluation import (
    compute_regression_metrics,
    should_replace_champion,
    time_based_split,
)
from src.models.explainability import compute_and_save_shap
from src.models.statistical import SarimaxForecaster

logger = logging.getLogger(__name__)


def run_training_pipeline(
    fast_mode: bool = False,
    reason: str = "scheduled_daily",
) -> Dict[str, Any]:
    store = FeatureStoreClient()
    df = store.read_dataframe(settings.fg_features_name, settings.fg_features_version)
    if df.empty:
        raise RuntimeError("Feature store is empty. Run `python -m src.pipelines.backfill` first.")

    labeled_df, _ = split_training_and_inference(df, horizon_hours=settings.forecast_horizon_hours)
    if len(labeled_df) < 100:
        raise RuntimeError(f"Not enough labeled rows for training ({len(labeled_df)} < 100).")

    feature_cols = get_feature_columns(labeled_df)
    train_df, val_df = time_based_split(labeled_df, val_fraction=0.2, min_val_rows=48)
    X_train, X_val = train_df[feature_cols], val_df[feature_cols]

    logger.info(
        "Training pipeline (%s): %d train rows, %d val rows, %d features.",
        reason,
        len(train_df),
        len(val_df),
        len(feature_cols),
    )

    champion_meta_path = MODELS_DIR / "champion_metrics.json"
    existing_champions: Dict[str, Any] = {}
    if champion_meta_path.exists():
        try:
            existing_champions = json.loads(champion_meta_path.read_text(encoding="utf-8"))
        except Exception:
            existing_champions = {}

    comparison_records: List[Dict[str, Any]] = []
    updated_champions: Dict[str, Any] = dict(existing_champions)

    lstm_epochs = 6 if fast_mode else 18
    rf_trees = 60 if fast_mode else 120

    for metric in TARGET_METRICS:
        target_col = f"target_{metric}"
        y_train = train_df[target_col]
        y_val = val_df[target_col]

        candidates = {
            "naive_24h": Naive24hBaseline(metric),
            "sarimax": SarimaxForecaster(max_history=360 if fast_mode else 720),
            "ridge": build_ridge_model(alpha=10.0),
            "random_forest": build_random_forest_model(n_estimators=rf_trees),
            "lstm_pytorch": LSTMForecaster(seq_len=12, epochs=lstm_epochs),
        }

        best_name = ""
        best_metrics: Dict[str, float] = {}
        best_model = None
        rf_fitted = None

        for model_name, model in candidates.items():
            try:
                model.fit(X_train, y_train)
                preds = model.predict(X_val)
                metrics = compute_regression_metrics(y_val.to_numpy(), preds)
                logger.info(
                    "  [%s] %-14s -> RMSE=%.4f MAE=%.4f R2=%.4f",
                    metric,
                    model_name,
                    metrics["rmse"],
                    metrics["mae"],
                    metrics["r2"],
                )
                comparison_records.append(
                    {
                        "metric": metric,
                        "model_name": model_name,
                        **metrics,
                        "trained_at": datetime.now(tz=timezone.utc).isoformat(),
                    }
                )
                if model_name == "random_forest":
                    rf_fitted = model

                if not best_metrics or metrics["rmse"] < best_metrics["rmse"]:
                    best_name = model_name
                    best_metrics = metrics
                    best_model = model
            except Exception as exc:
                logger.warning("Model %s failed on %s: %s", model_name, metric, exc)

        # Compute SHAP explanations on the Random Forest model
        if rf_fitted is not None:
            compute_and_save_shap(metric, rf_fitted, X_val)

        # Compare best challenger against previously registered champion
        prev_rmse = existing_champions.get(metric, {}).get("rmse")
        if best_model is not None and should_replace_champion(best_metrics["rmse"], prev_rmse):
            bundle = {
                "model": best_model,
                "model_name": best_name,
                "feature_cols": feature_cols,
                "metrics": best_metrics,
                "trained_at": datetime.now(tz=timezone.utc).isoformat(),
            }
            out_path = MODELS_DIR / f"champion_{metric}.joblib"
            joblib.dump(bundle, out_path)
            updated_champions[metric] = {
                "model_name": best_name,
                **best_metrics,
                "promoted_at": datetime.now(tz=timezone.utc).isoformat(),
                "reason": reason,
            }
            logger.info("PROMOTED %s for %s (RMSE %.4f vs prev %s).", best_name, metric, best_metrics["rmse"], prev_rmse)
        else:
            logger.info("KEPT existing champion for %s (challenger RMSE %.4f vs prev %s).", metric, best_metrics.get("rmse", float("nan")), prev_rmse)

    # Train auxiliary rain probability classifier
    if "target_rain_occurred" in train_df.columns:
        rain_clf = SafeClassifierWrapper(build_rain_classifier(n_estimators=rf_trees))
        rain_clf.fit(X_train, train_df["target_rain_occurred"])
        joblib.dump(
            {"model": rain_clf, "feature_cols": feature_cols, "model_name": "random_forest_clf"},
            MODELS_DIR / "champion_rain_clf.joblib",
        )

    # Train auxiliary wind direction sin/cos regressors
    for aux in ("wind_dir_sin", "wind_dir_cos"):
        tcol = f"target_{aux}"
        if tcol in train_df.columns:
            m = build_random_forest_model(n_estimators=min(rf_trees, 80))
            m.fit(X_train, train_df[tcol])
            joblib.dump(
                {"model": m, "feature_cols": feature_cols, "model_name": "random_forest"},
                MODELS_DIR / f"champion_{aux}.joblib",
            )

    champion_meta_path.write_text(json.dumps(updated_champions, indent=2), encoding="utf-8")
    pd.DataFrame(comparison_records).to_csv(MODELS_DIR / "model_comparison.csv", index=False)

    # Register aggregate model bundle in Hopsworks Model Registry
    avg_rmse = float(
        pd.Series([v["rmse"] for v in updated_champions.values() if isinstance(v.get("rmse"), (int, float))]).mean()
    )
    store.register_model(
        model_name=f"agentweather_{settings.city_name.lower()}_champion",
        model_dir=MODELS_DIR,
        metrics={"avg_validation_rmse": round(avg_rmse, 4)},
        description=f"AgentWeather champion ensemble for {settings.city_name} (reason={reason}).",
    )

    return {
        "champions": updated_champions,
        "comparison_count": len(comparison_records),
    }


def main() -> None:
    logging.basicConfig(level=logging.INFO, format="%(asctime)s %(levelname)s %(name)s: %(message)s")
    parser = argparse.ArgumentParser(description="Train & evaluate AgentWeather models.")
    parser.add_argument("--fast", action="store_true", help="Use fewer epochs/trees for rapid testing.")
    parser.add_argument("--reason", type=str, default="manual_run", help="Trigger reason logged with model promotion.")
    args = parser.parse_args()
    run_training_pipeline(fast_mode=args.fast, reason=args.reason)


if __name__ == "__main__":
    main()
