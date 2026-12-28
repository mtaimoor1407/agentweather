"""Fixed hazard rules across all six weather and air-quality metrics."""

from __future__ import annotations

from typing import Any, Dict, List


def evaluate_hazard_rules(forecast_summary: Dict[str, Dict[str, Any]]) -> List[Dict[str, Any]]:
    """Evaluate deterministic safety thresholds for all six metrics.

    Expects `forecast_summary[metric]` to contain `max`, `min`, `mean`, `unit`.
    Returns a list of triggered hazard dicts ordered by severity.
    """
    alerts: List[Dict[str, Any]] = []

    def _get(metric: str, stat: str, default: float = 0.0) -> float:
        entry = forecast_summary.get(metric)
        if not entry:
            return default
        val = entry.get(stat)
        return float(val) if val is not None else default

    # 1. AQI (US EPA scale)
    aqi_max = _get("aqi", "max")
    if aqi_max >= 301:
        alerts.append(_rule("aqi", "critical", aqi_max, "AQI", "Hazardous air quality (>= 301)"))
    elif aqi_max >= 201:
        alerts.append(_rule("aqi", "high", aqi_max, "AQI", "Very Unhealthy air quality (201–300)"))
    elif aqi_max >= 151:
        alerts.append(_rule("aqi", "high", aqi_max, "AQI", "Unhealthy air quality (151–200)"))
    elif aqi_max >= 101:
        alerts.append(_rule("aqi", "moderate", aqi_max, "AQI", "Unhealthy for Sensitive Groups (101–150)"))

    # 2. Temperature (°C)
    temp_max = _get("temperature_c", "max")
    temp_min = _get("temperature_c", "min", default=20.0)
    if temp_max >= 42:
        alerts.append(_rule("temperature_c", "critical", temp_max, "°C", "Extreme heatwave risk (>= 42°C)"))
    elif temp_max >= 38:
        alerts.append(_rule("temperature_c", "high", temp_max, "°C", "Heat advisory (>= 38°C)"))
    elif temp_min <= 2:
        alerts.append(_rule("temperature_c", "high", temp_min, "°C", "Frost / near-freezing risk (<= 2°C)"))

    # 3. Precipitation (mm/h) & Rain Probability (%)
    rain_max = _get("precipitation_mm", "max")
    rain_prob = _get("rain_probability", "max")
    if rain_max >= 15.0:
        alerts.append(_rule("precipitation_mm", "critical", rain_max, "mm/h", "Heavy rain / localized flooding risk"))
    elif rain_max >= 5.0 or rain_prob >= 75.0:
        alerts.append(_rule("precipitation_mm", "moderate", rain_max, "mm/h", "Moderate-to-likely rainfall expected"))

    # 4. Humidity (%)
    hum_max = _get("humidity_pct", "max")
    hum_min = _get("humidity_pct", "min", default=50.0)
    if hum_max >= 90 and temp_max >= 30:
        alerts.append(_rule("humidity_pct", "high", hum_max, "%", "Oppressive humidity + heat stress"))
    elif hum_min <= 18:
        alerts.append(_rule("humidity_pct", "moderate", hum_min, "%", "Very dry air advisory (<= 18%)"))

    # 5. UV Index
    uv_max = _get("uv_index", "max")
    if uv_max >= 11:
        alerts.append(_rule("uv_index", "critical", uv_max, "UV", "Extreme UV radiation (>= 11)"))
    elif uv_max >= 8:
        alerts.append(_rule("uv_index", "high", uv_max, "UV", "Very High UV radiation (8–10.9)"))
    elif uv_max >= 6:
        alerts.append(_rule("uv_index", "moderate", uv_max, "UV", "High UV exposure (6–7.9)"))

    # 6. Wind Speed (m/s)
    wind_max = _get("wind_speed_ms", "max")
    if wind_max >= 17.2:
        alerts.append(_rule("wind_speed_ms", "critical", wind_max, "m/s", "Gale-force winds (>= 17.2 m/s)"))
    elif wind_max >= 10.8:
        alerts.append(_rule("wind_speed_ms", "high", wind_max, "m/s", "Strong wind advisory (>= 10.8 m/s)"))

    sev_rank = {"critical": 0, "high": 1, "moderate": 2}
    return sorted(alerts, key=lambda a: sev_rank.get(a["severity"], 3))


def _rule(metric: str, severity: str, value: float, unit: str, reason: str) -> Dict[str, Any]:
    return {
        "metric": metric,
        "severity": severity,
        "peak_value": round(float(value), 2),
        "unit": unit,
        "reason": reason,
    }


def build_fallback_alert_text(rule: Dict[str, Any], city: str) -> Dict[str, str]:
    """Deterministic audience-specific guidance used when LLM is unavailable."""
    metric = rule["metric"]
    val = rule["peak_value"]
    unit = rule["unit"]
    reason = rule["reason"]

    base = f"{city} alert ({rule['severity'].upper()}): {reason} — peak {val} {unit} expected within 24h."
    audience_templates = {
        "aqi": (
            "Limit prolonged outdoor exertion and keep windows closed during peak pollution.",
            "People with asthma, heart disease, children, and older adults should remain indoors with air filtration.",
            "Wear a well-fitted N95/KN95 respirator outdoors and schedule heavy tasks for lower-AQI hours.",
        ),
        "temperature_c": (
            "Stay hydrated, avoid peak afternoon sun, and wear light breathable clothing.",
            "Check on elderly relatives, infants, and those with cardiovascular conditions.",
            "Take mandatory shade and water breaks every 20–30 minutes; watch for heat exhaustion symptoms.",
        ),
        "precipitation_mm": (
            "Allow extra commute time and avoid standing water or underpasses during heavy rain.",
            "Keep essential medications dry and plan indoor backup routes for mobility-limited travelers.",
            "Pause rooftop or electrical outdoor work during downpours and wear waterproof high-visibility gear.",
        ),
        "humidity_pct": (
            "Drink fluids regularly and monitor indoor ventilation to prevent discomfort or dehydration.",
            "Respiratory-sensitive individuals should stay in climate-controlled environments.",
            "Adjust work/rest cycles and hydrate with electrolytes during oppressive humidity.",
        ),
        "uv_index": (
            "Apply broad-spectrum SPF 30+, wear sunglasses, and seek shade between 10:00 and 16:00.",
            "Children and fair-skinned or photosensitive individuals should minimize direct midday sun.",
            "Wear UPF-rated long sleeves, a wide-brim hat, and reapply sunscreen every 2 hours.",
        ),
        "wind_speed_ms": (
            "Secure loose balcony or yard items and watch for blowing dust and falling branches.",
            "Avoid wooded parks and keep inhalers handy if dust levels rise.",
            "Suspend crane, scaffolding, and ladder operations until wind gusts subside.",
        ),
    }
    pub, sens, work = audience_templates.get(
        metric,
        (
            "Stay aware of changing local conditions over the next 24 hours.",
            "Sensitive groups should take extra precautions and monitor updates.",
            "Follow site safety guidance and adjust outdoor schedules as conditions evolve.",
        ),
    )
    return {
        "headline": base,
        "general_public": pub,
        "sensitive_groups": sens,
        "outdoor_workers": work,
    }
