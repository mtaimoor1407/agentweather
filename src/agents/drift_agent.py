"""Node 4: Drift Agent — monitors data & model drift and triggers retraining when needed."""

from __future__ import annotations

import json
import logging
from typing import Any, Dict, List

import requests

from src.agents.state import AgentWeatherState
from src.config import MODELS_DIR, settings
from src.features.feature_store import FeatureStoreClient
from src.monitoring.drift import detect_data_drift, detect_model_drift
from src.monitoring.ledger import MonitoringLedger

logger = logging.getLogger(__name__)


def _dispatch_github_retrain(run_id: str, reason: str) -> bool:
    """Trigger the GitHub Actions training workflow via repository workflow_dispatch."""
    if not settings.has_github_dispatch:
        logger.info("GitHub dispatch token not configured; skipping remote retrain trigger.")
        return False
    url = (
        f"https://api.github.com/repos/{settings.github_repository}"
        "/actions/workflows/training_pipeline.yml/dispatches"
    )
    headers = {
        "Authorization": f"Bearer {settings.github_actions_token}",
        "Accept": "application/vnd.github+json",
    }
    payload = {"ref": "main", "inputs": {"reason": f"drift:{run_id}:{reason[:120]}"}}
    try:
        resp = requests.post(url, headers=headers, json=payload, timeout=15)
        if resp.status_code in (200, 204):
            logger.info("Dispatched drift-triggered retraining workflow successfully.")
            return True
        logger.warning("GitHub dispatch returned %s: %s", resp.status_code, resp.text)
        return False
    except Exception as exc:
        logger.warning("GitHub dispatch failed: %s", exc)
        return False


def drift_agent_node(
    state: AgentWeatherState,
    store: FeatureStoreClient,
    ledger: MonitoringLedger,
) -> Dict[str, Any]:
    """Run data drift (PSI/KS) and model drift (MAE ratio) checks and log all events."""
    run_id = state["run_id"]
    features_df = store.read_dataframe(settings.fg_features_name, settings.fg_features_version)
    forecast_df = store.read_dataframe(settings.fg_forecast_ledger_name, settings.fg_forecast_ledger_version)

    events: List[Dict[str, Any]] = []
    if len(features_df) >= 72:
        # Compare newest 48h live window against earlier historical training reference
        live_window = features_df.tail(48)
        ref_window = features_df.iloc[:-48]
        events.extend(detect_data_drift(ref_window, live_window))

    val_maes: Dict[str, float] = {}
    meta_path = MODELS_DIR / "champion_metrics.json"
    if meta_path.exists():
        meta = json.loads(meta_path.read_text(encoding="utf-8"))
        for metric, info in meta.items():
            mae = info.get("mae")
            if isinstance(mae, (int, float)):
                val_maes[metric] = float(mae)

    if not forecast_df.empty and not features_df.empty and val_maes:
        events.extend(detect_model_drift(forecast_df, features_df, val_maes))

    ledger.log_drift_events(run_id, events)

    detected = [ev for ev in events if ev.get("detected")]
    retrain_triggered = False
    if detected:
        reason = ", ".join(f"{e['metric']}:{e['drift_type']}={e['score']}" for e in detected[:4])
        logger.warning("Drift detected (%s). Attempting retrain trigger.", reason)
        retrain_triggered = _dispatch_github_retrain(run_id, reason)

    return {
        "drift_events": events,
        "drift_detected": len(detected) > 0,
        "retrain_triggered": retrain_triggered,
    }
