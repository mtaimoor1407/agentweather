"""Structured logging ledgers persisted in Hopsworks Feature Store (+ local mirror)."""

from __future__ import annotations

from datetime import datetime, timezone
from typing import Any, Dict, List

import pandas as pd

from src.config import settings
from src.features.feature_store import FeatureStoreClient


class MonitoringLedger:
    """Manages Forecast Ledger, Agent Call Log, Failure Log, and Drift Log."""

    def __init__(self, store: FeatureStoreClient) -> None:
        self.store = store

    def log_forecasts(self, run_id: str, forecasts: List[Dict[str, Any]]) -> None:
        if not forecasts:
            return
        now = datetime.now(tz=timezone.utc)
        rows = []
        for item in forecasts:
            target_ts = pd.to_datetime(item["target_time"], utc=True)
            rows.append(
                {
                    "event_id": f"{run_id}_{item['metric']}_{target_ts.strftime('%Y%m%d%H')}",
                    "timestamp": now,
                    "target_time": target_ts,
                    "run_id": run_id,
                    "metric": str(item["metric"]),
                    "forecast_value": float(item["forecast_value"]),
                    "model_name": str(item.get("model_name", "champion")),
                }
            )
        df = pd.DataFrame(rows)
        self.store.upsert_dataframe(
            df,
            name=settings.fg_forecast_ledger_name,
            version=settings.fg_forecast_ledger_version,
            primary_key=["event_id"],
            event_time="timestamp",
            description="AgentWeather forecast ledger logging every model prediction.",
        )

    def log_agent_call(
        self,
        run_id: str,
        agent_name: str,
        prompt: str,
        response: str,
        latency_ms: float,
        status: str,
        model: str,
    ) -> None:
        now = datetime.now(tz=timezone.utc)
        df = pd.DataFrame(
            [
                {
                    "event_id": f"{run_id}_{agent_name}_{int(now.timestamp() * 1000)}",
                    "timestamp": now,
                    "run_id": run_id,
                    "agent_name": agent_name,
                    "model": model,
                    "prompt": prompt[:4000],
                    "response": response[:4000],
                    "latency_ms": round(float(latency_ms), 2),
                    "status": status,
                }
            ]
        )
        self.store.upsert_dataframe(
            df,
            name=settings.fg_agent_calls_name,
            version=settings.fg_agent_calls_version,
            primary_key=["event_id"],
            event_time="timestamp",
            description="AgentWeather LLM agent call audit log.",
        )

    def log_agent_failure(
        self,
        run_id: str,
        agent_name: str,
        prompt: str,
        error: str,
        fallback_used: bool = True,
    ) -> None:
        now = datetime.now(tz=timezone.utc)
        df = pd.DataFrame(
            [
                {
                    "event_id": f"{run_id}_{agent_name}_fail_{int(now.timestamp() * 1000)}",
                    "timestamp": now,
                    "run_id": run_id,
                    "agent_name": agent_name,
                    "prompt": prompt[:4000],
                    "error": error[:2000],
                    "fallback_used": bool(fallback_used),
                }
            ]
        )
        self.store.upsert_dataframe(
            df,
            name=settings.fg_agent_failures_name,
            version=settings.fg_agent_failures_version,
            primary_key=["event_id"],
            event_time="timestamp",
            description="AgentWeather failed LLM call log.",
        )

    def log_drift_events(self, run_id: str, events: List[Dict[str, Any]]) -> None:
        if not events:
            return
        now = datetime.now(tz=timezone.utc)
        rows = []
        for idx, ev in enumerate(events):
            rows.append(
                {
                    "event_id": f"{run_id}_{ev['metric']}_{ev['drift_type']}_{idx}",
                    "timestamp": now,
                    "run_id": run_id,
                    "metric": str(ev["metric"]),
                    "drift_type": str(ev["drift_type"]),
                    "score": float(ev["score"]),
                    "threshold": float(ev["threshold"]),
                    "detected": bool(ev.get("detected", False)),
                    "action_taken": str(ev.get("action_taken", "monitor")),
                }
            )
        df = pd.DataFrame(rows)
        self.store.upsert_dataframe(
            df,
            name=settings.fg_drift_log_name,
            version=settings.fg_drift_log_version,
            primary_key=["event_id"],
            event_time="timestamp",
            description="AgentWeather data and model drift events log.",
        )
