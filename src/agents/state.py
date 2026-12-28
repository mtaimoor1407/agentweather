"""Shared LangGraph state schema passed across all four AgentWeather nodes."""

from __future__ import annotations

from typing import Any, Dict, List, TypedDict


class AgentWeatherState(TypedDict, total=False):
    run_id: str
    city: str
    timestamp_utc: str
    run_report: bool

    # Node 1: Forecast Agent outputs
    latest_features: Dict[str, Any]
    forecasts: List[Dict[str, Any]]
    forecast_summary: Dict[str, Dict[str, Any]]

    # Node 2: Alert Agent outputs
    triggered_rules: List[Dict[str, Any]]
    alerts: List[Dict[str, Any]]
    has_new_alert: bool

    # Node 3: Weather Report Agent outputs
    weather_report: str
    report_source: str

    # Node 4: Drift Agent outputs
    drift_events: List[Dict[str, Any]]
    drift_detected: bool
    retrain_triggered: bool

    # Audit trail
    errors: List[str]
