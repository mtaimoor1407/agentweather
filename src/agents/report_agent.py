"""Node 3: Weather Report Agent — writes a news-style forecast report daily or on new alerts."""

from __future__ import annotations

import json
from typing import Any, Dict

from src.agents.llm_client import LoggedLLMClient
from src.agents.state import AgentWeatherState


def _fallback_report(city: str, summary: Dict[str, Any], alerts: list[Dict[str, Any]]) -> str:
    aqi = summary.get("aqi", {})
    temp = summary.get("temperature_c", {})
    rain = summary.get("precipitation_mm", {})
    rain_p = summary.get("rain_probability", {})
    hum = summary.get("humidity_pct", {})
    uv = summary.get("uv_index", {})
    wind = summary.get("wind_speed_ms", {})
    wdir = summary.get("wind_direction_deg", {})

    alert_line = (
        f"Active advisories ({len(alerts)}): {alerts[0]['headline']}"
        if alerts
        else "No severe weather or air-quality advisories are currently active."
    )

    return (
        f"**{city} 24-Hour Weather & Air Quality Briefing**\n\n"
        f"Over the next 24 hours, {city} is forecast to see temperatures ranging from "
        f"{temp.get('min', 'N/A')}°C to {temp.get('max', 'N/A')}°C, with humidity hovering between "
        f"{hum.get('min', 'N/A')}% and {hum.get('max', 'N/A')}%. "
        f"Peak precipitation is projected around {rain.get('max', 0)} mm/h "
        f"(rain probability up to {rain_p.get('max', 0)}%).\n\n"
        f"Air quality is expected to peak near AQI {aqi.get('max', 'N/A')} (mean {aqi.get('mean', 'N/A')}), "
        f"while UV levels may reach {uv.get('max', 'N/A')}. "
        f"Winds are forecast up to {wind.get('max', 'N/A')} m/s from the {wdir.get('compass', 'variable')} "
        f"({wdir.get('latest_24h', 'N/A')}°).\n\n"
        f"{alert_line}"
    )


def report_agent_node(state: AgentWeatherState, llm: LoggedLLMClient) -> Dict[str, Any]:
    """Generate a single concise news-style weather report."""
    run_id = state["run_id"]
    city = state.get("city", "Lahore")
    summary = state.get("forecast_summary", {})
    alerts = state.get("alerts", [])
    should_run = state.get("run_report", True) or state.get("has_new_alert", False)

    if not should_run:
        return {"weather_report": "", "report_source": "skipped"}

    system_prompt = (
        "You are a crisp broadcast meteorologist writing a 2–3 paragraph news-style 24-hour "
        "weather and air-quality report. Include exact numbers for all six metrics: AQI, "
        "temperature, precipitation/rain probability, humidity, UV index, and wind speed/direction. "
        "End with practical takeaway advice if any alert is active."
    )
    user_prompt = (
        f"City: {city}\n"
        f"24-Hour Forecast Summary:\n{json.dumps(summary, indent=2)}\n"
        f"Active Alerts:\n{json.dumps(alerts, indent=2)}"
    )

    text, source = llm.generate_with_fallback(
        run_id=run_id,
        agent_name="weather_report_agent",
        system_prompt=system_prompt,
        user_prompt=user_prompt,
        fallback_fn=lambda: _fallback_report(city, summary, alerts),
        temperature=0.35,
        max_tokens=450,
    )
    return {"weather_report": text, "report_source": source}
