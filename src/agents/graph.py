"""LangGraph StateGraph wiring all four AgentWeather agents together."""

from __future__ import annotations

import json
import uuid
from datetime import datetime, timezone
from typing import Any, Dict

from langgraph.graph import END, StateGraph

from src.agents.alert_agent import alert_agent_node
from src.agents.drift_agent import drift_agent_node
from src.agents.forecast_agent import forecast_agent_node
from src.agents.llm_client import LoggedLLMClient
from src.agents.report_agent import report_agent_node
from src.agents.state import AgentWeatherState
from src.config import ARTIFACTS_DIR, settings
from src.features.feature_store import FeatureStoreClient
from src.monitoring.ledger import MonitoringLedger


def build_agent_graph(store: FeatureStoreClient, ledger: MonitoringLedger):
    """Compile the single LangGraph graph connecting all 4 agents."""
    llm = LoggedLLMClient(ledger)
    graph = StateGraph(AgentWeatherState)

    graph.add_node("forecast_agent", lambda s: forecast_agent_node(s, store, ledger))
    graph.add_node("alert_agent", lambda s: alert_agent_node(s, llm))
    graph.add_node("report_agent", lambda s: report_agent_node(s, llm))
    graph.add_node("drift_agent", lambda s: drift_agent_node(s, store, ledger))

    graph.set_entry_point("forecast_agent")
    graph.add_edge("forecast_agent", "alert_agent")
    graph.add_edge("alert_agent", "report_agent")
    graph.add_edge("report_agent", "drift_agent")
    graph.add_edge("drift_agent", END)

    return graph.compile()


def run_agent_workflow(
    store: FeatureStoreClient | None = None,
    run_report: bool = True,
) -> Dict[str, Any]:
    """Execute the full 4-agent LangGraph pipeline and persist the latest state snapshot."""
    fs = store or FeatureStoreClient()
    ledger = MonitoringLedger(fs)
    app = build_agent_graph(fs, ledger)

    run_id = f"run_{datetime.now(tz=timezone.utc).strftime('%Y%m%dT%H%M%S')}_{uuid.uuid4().hex[:6]}"
    initial_state: AgentWeatherState = {
        "run_id": run_id,
        "city": settings.city_name,
        "timestamp_utc": datetime.now(tz=timezone.utc).isoformat(),
        "run_report": run_report,
        "errors": [],
    }
    final_state = app.invoke(initial_state)

    # Save latest snapshot JSON for fast dashboard rendering
    snapshot_path = ARTIFACTS_DIR / "latest_agent_state.json"
    snapshot_path.write_text(json.dumps(final_state, indent=2, default=str), encoding="utf-8")
    return final_state
