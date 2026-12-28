"""Node 2: Alert Agent — checks fixed rules across all 6 metrics and drafts audience alerts."""

from __future__ import annotations

import json
from typing import Any, Dict, List

from src.agents.alert_rules import build_fallback_alert_text, evaluate_hazard_rules
from src.agents.llm_client import LoggedLLMClient
from src.agents.state import AgentWeatherState


def alert_agent_node(state: AgentWeatherState, llm: LoggedLLMClient) -> Dict[str, Any]:
    """Evaluate hazard rules and generate guidance for general public, sensitive groups, and outdoor workers."""
    run_id = state["run_id"]
    city = state.get("city", "Lahore")
    summary = state.get("forecast_summary", {})
    rules = evaluate_hazard_rules(summary)

    if not rules:
        return {
            "triggered_rules": [],
            "alerts": [],
            "has_new_alert": False,
        }

    alerts: List[Dict[str, Any]] = []
    system_prompt = (
        "You are a public safety meteorologist. Write concise, accurate weather & air-quality alerts. "
        "Return strict JSON with keys: headline, general_public, sensitive_groups, outdoor_workers."
    )
    user_prompt = (
        f"City: {city}\n"
        f"Triggered hazards over the next 24 hours:\n{json.dumps(rules, indent=2)}\n"
        "Generate one JSON object summarizing the most urgent advice for each of the three groups."
    )

    def _fallback() -> str:
        primary = build_fallback_alert_text(rules[0], city)
        return json.dumps(primary)

    raw_text, source = llm.generate_with_fallback(
        run_id=run_id,
        agent_name="alert_agent",
        system_prompt=system_prompt,
        user_prompt=user_prompt,
        fallback_fn=_fallback,
        temperature=0.2,
        max_tokens=350,
    )

    parsed: Dict[str, str]
    try:
        cleaned = raw_text.strip()
        if cleaned.startswith("```"):
            cleaned = cleaned.strip("`").replace("json", "", 1).strip()
        parsed = json.loads(cleaned)
        for req_key in ("headline", "general_public", "sensitive_groups", "outdoor_workers"):
            if req_key not in parsed:
                raise ValueError(f"Missing key {req_key}")
    except Exception:
        parsed = build_fallback_alert_text(rules[0], city)
        source = "fallback"

    for rule in rules:
        fallback_card = build_fallback_alert_text(rule, city)
        alerts.append(
            {
                **rule,
                "headline": parsed["headline"] if rule is rules[0] else fallback_card["headline"],
                "general_public": parsed["general_public"] if rule is rules[0] else fallback_card["general_public"],
                "sensitive_groups": parsed["sensitive_groups"] if rule is rules[0] else fallback_card["sensitive_groups"],
                "outdoor_workers": parsed["outdoor_workers"] if rule is rules[0] else fallback_card["outdoor_workers"],
                "source": source if rule is rules[0] else "rule_template",
            }
        )

    return {
        "triggered_rules": rules,
        "alerts": alerts,
        "has_new_alert": True,
    }
