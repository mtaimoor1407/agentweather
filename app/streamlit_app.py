"""AgentWeather — Modern Responsive Streamlit Dashboard.

Features:
  - Glassmorphic responsive CSS Grid KPI cards with fixed min-heights (zero CLS)
  - Smooth fade/slide transitions across tabs and cards
  - Shimmer skeleton loaders during live data refresh + optimistic toast feedback
  - Clear, actionable empty states across every panel
  - Interactive Plotly charts matching the dark theme
"""

from __future__ import annotations

import html
import json
import re
import sys
import time
from pathlib import Path
from typing import Tuple

import pandas as pd
import plotly.express as px
import plotly.graph_objects as go
import streamlit as st

import os

ROOT_DIR = Path(__file__).resolve().parent.parent
if str(ROOT_DIR) not in sys.path:
    sys.path.insert(0, str(ROOT_DIR))

# Bridge Streamlit Cloud secrets into os.environ before importing src.config
try:
    for _k, _v in st.secrets.items():
        if isinstance(_v, (str, int, float, bool)) and _k not in os.environ:
            os.environ[_k] = str(_v)
except Exception:
    pass

from src.config import (
    ARTIFACTS_DIR,
    EDA_DIR,
    METRIC_DISPLAY_NAMES,
    METRIC_UNITS,
    MODELS_DIR,
    SHAP_DIR,
    TARGET_METRICS,
    settings,
)
from src.features.feature_store import FeatureStoreClient

st.set_page_config(
    page_title=f"AgentWeather — {settings.city_name}",
    page_icon="🌤️",
    layout="wide",
    initial_sidebar_state="expanded",
)

# ------------------------------------------------------------------
# Design System: Responsive Grid, Shimmer Skeletons, Smooth Transitions
# ------------------------------------------------------------------
CUSTOM_CSS = """
<style>
  @import url('https://fonts.googleapis.com/css2?family=Inter:wght@400;500;600;700;800&display=swap');

  html, body, [class*="css"] {
    font-family: 'Inter', -apple-system, BlinkMacSystemFont, 'Segoe UI', sans-serif;
  }

  /* Main background subtle depth */
  .stApp {
    background: radial-gradient(circle at 12% 10%, rgba(56, 189, 248, 0.08), transparent 36%),
                radial-gradient(circle at 88% 8%, rgba(99, 102, 241, 0.08), transparent 36%),
                #0b1120;
    color: #e2e8f0;
  }

  /* Keyframes for smooth transitions & shimmer skeleton */
  @keyframes fadeSlideIn {
    from { opacity: 0; transform: translateY(8px); }
    to   { opacity: 1; transform: translateY(0); }
  }
  @keyframes shimmer {
    0%   { background-position: -200% 0; }
    100% { background-position: 200% 0; }
  }
  @keyframes pulseDot {
    0%, 100% { opacity: 1; transform: scale(1); }
    50%      { opacity: 0.45; transform: scale(0.9); }
  }

  /* Smooth tab panel entrance */
  div[data-testid="stTabs"] div[role="tabpanel"] {
    animation: fadeSlideIn 0.32s cubic-bezier(0.22, 1, 0.36, 1);
  }

  /* Clean pill-style tabs */
  button[data-baseweb="tab"] {
    font-weight: 600;
    font-size: 0.92rem;
    padding: 0.55rem 1.05rem;
    border-radius: 10px 10px 0 0;
    transition: background 0.2s ease, color 0.2s ease;
  }
  button[data-baseweb="tab"]:hover {
    background: rgba(56, 189, 248, 0.09);
  }

  /* Responsive KPI grid (prevents layout shift across screen sizes) */
  .kpi-grid {
    display: grid;
    grid-template-columns: repeat(auto-fit, minmax(245px, 1fr));
    gap: 14px;
    margin: 10px 0 22px 0;
  }
  .metric-card {
    background: linear-gradient(145deg, rgba(15, 23, 42, 0.92), rgba(30, 41, 59, 0.72));
    border: 1px solid rgba(148, 163, 184, 0.16);
    border-radius: 16px;
    padding: 18px 20px;
    min-height: 132px;
    display: flex;
    flex-direction: column;
    justify-content: space-between;
    backdrop-filter: blur(10px);
    box-shadow: 0 4px 20px rgba(0, 0, 0, 0.22);
    transition: transform 0.22s ease, border-color 0.22s ease, box-shadow 0.22s ease;
    animation: fadeSlideIn 0.35s ease both;
  }
  .metric-card:hover {
    transform: translateY(-3px);
    border-color: rgba(56, 189, 248, 0.45);
    box-shadow: 0 10px 28px rgba(14, 165, 233, 0.14);
  }
  .metric-top {
    display: flex;
    justify-content: space-between;
    align-items: center;
    gap: 8px;
  }
  .metric-label {
    font-size: 0.76rem;
    font-weight: 600;
    color: #94a3b8;
    text-transform: uppercase;
    letter-spacing: 0.06em;
  }
  .metric-val {
    font-size: 1.85rem;
    font-weight: 800;
    color: #f8fafc;
    margin: 6px 0 4px 0;
    line-height: 1.15;
    font-variant-numeric: tabular-nums;
  }
  .metric-unit {
    font-size: 0.95rem;
    font-weight: 500;
    color: #94a3b8;
    margin-left: 3px;
  }
  .metric-sub {
    font-size: 0.78rem;
    color: #cbd5e1;
    line-height: 1.35;
  }

  /* Status badges */
  .badge {
    display: inline-block;
    padding: 3px 9px;
    border-radius: 999px;
    font-size: 0.70rem;
    font-weight: 700;
    letter-spacing: 0.03em;
    white-space: nowrap;
  }
  .badge-good     { background: rgba(34, 197, 94, 0.16);  color: #4ade80; border: 1px solid rgba(74, 222, 128, 0.35); }
  .badge-moderate { background: rgba(234, 179, 8, 0.16);  color: #facc15; border: 1px solid rgba(250, 204, 21, 0.35); }
  .badge-high     { background: rgba(249, 115, 22, 0.16); color: #fb923c; border: 1px solid rgba(251, 146, 60, 0.35); }
  .badge-critical { background: rgba(239, 68, 68, 0.18);  color: #f87171; border: 1px solid rgba(248, 113, 113, 0.40); }
  .badge-info     { background: rgba(56, 189, 248, 0.14); color: #38bdf8; border: 1px solid rgba(56, 189, 248, 0.35); }

  /* Skeleton shimmer placeholders (prevents layout shift while loading) */
  .skeleton-card {
    height: 132px;
    border-radius: 16px;
    background: linear-gradient(90deg, #131c31 25%, #1e2c4a 50%, #131c31 75%);
    background-size: 200% 100%;
    animation: shimmer 1.35s infinite linear;
    border: 1px solid rgba(148, 163, 184, 0.1);
  }

  /* Hero banner */
  .hero-bar {
    display: flex;
    flex-wrap: wrap;
    justify-content: space-between;
    align-items: center;
    gap: 12px;
    padding: 18px 22px;
    border-radius: 18px;
    background: linear-gradient(125deg, rgba(14, 116, 144, 0.22), rgba(30, 41, 59, 0.72));
    border: 1px solid rgba(56, 189, 248, 0.24);
    margin-bottom: 18px;
    animation: fadeSlideIn 0.3s ease both;
  }
  .hero-title { font-size: 1.65rem; font-weight: 800; color: #f8fafc; margin: 0; }
  .hero-sub { font-size: 0.9rem; color: #cbd5e1; margin: 4px 0 0 0; }
  .live-pill {
    display: inline-flex;
    align-items: center;
    gap: 8px;
    padding: 6px 12px;
    border-radius: 999px;
    background: rgba(15, 23, 42, 0.72);
    border: 1px solid rgba(74, 222, 128, 0.32);
    color: #bbf7d0;
    font-size: 0.78rem;
    font-weight: 600;
  }
  .live-dot {
    width: 8px;
    height: 8px;
    border-radius: 50%;
    background: #4ade80;
    animation: pulseDot 1.8s infinite ease-in-out;
  }

  /* News report card */
  .report-box {
    background: linear-gradient(145deg, rgba(15, 23, 42, 0.9), rgba(23, 37, 84, 0.35));
    border: 1px solid rgba(56, 189, 248, 0.25);
    border-left: 4px solid #38bdf8;
    border-radius: 14px;
    padding: 20px 24px;
    min-height: 120px;
    color: #e2e8f0;
    line-height: 1.68;
    font-size: 0.95rem;
    animation: fadeSlideIn 0.38s ease both;
  }

  /* Alert cards */
  .alert-card {
    border-radius: 14px;
    padding: 16px 18px;
    margin-bottom: 12px;
    border: 1px solid rgba(148, 163, 184, 0.14);
    animation: fadeSlideIn 0.32s ease both;
  }
  .alert-critical { border-left: 5px solid #ef4444; background: rgba(127, 29, 29, 0.22); }
  .alert-high     { border-left: 5px solid #f97316; background: rgba(124, 45, 18, 0.22); }
  .alert-moderate { border-left: 5px solid #eab308; background: rgba(113, 63, 18, 0.20); }
  .audience-grid {
    display: grid;
    grid-template-columns: repeat(auto-fit, minmax(210px, 1fr));
    gap: 10px;
    margin-top: 12px;
  }
  .audience-tile {
    background: rgba(15, 23, 42, 0.65);
    border: 1px solid rgba(148, 163, 184, 0.12);
    border-radius: 10px;
    padding: 10px 12px;
    font-size: 0.84rem;
    line-height: 1.45;
  }

  /* Friendly empty state card (zero CLS) */
  .empty-state {
    min-height: 170px;
    display: flex;
    flex-direction: column;
    align-items: center;
    justify-content: center;
    text-align: center;
    padding: 28px 20px;
    border-radius: 16px;
    border: 1px dashed rgba(148, 163, 184, 0.32);
    background: rgba(15, 23, 42, 0.48);
    margin: 10px 0 18px 0;
    animation: fadeSlideIn 0.3s ease both;
  }
  .empty-icon { font-size: 2rem; margin-bottom: 8px; }
  .empty-title { font-size: 1.02rem; font-weight: 700; color: #f1f5f9; margin-bottom: 4px; }
  .empty-desc { font-size: 0.86rem; color: #94a3b8; max-width: 520px; line-height: 1.5; }
  .empty-cmd {
    margin-top: 10px;
    padding: 6px 12px;
    border-radius: 8px;
    background: #0f172a;
    border: 1px solid rgba(56, 189, 248, 0.25);
    color: #7dd3fc;
    font-family: ui-monospace, SFMono-Regular, Menlo, monospace;
    font-size: 0.8rem;
  }

  /* Mobile tweaks */
  @media (max-width: 640px) {
    .hero-title { font-size: 1.32rem; }
    .metric-val { font-size: 1.52rem; }
    .report-box { padding: 14px 16px; }
  }
</style>
"""


def _render_html(markup: str) -> None:
    """Strip leading indentation and blank lines so Streamlit never parses HTML as a code block."""
    compact = "\n".join(line.strip() for line in markup.splitlines() if line.strip())
    st.markdown(compact, unsafe_allow_html=True)


def _md_inline_to_html(text: str) -> str:
    """Safely escape LLM/template text while preserving bold, italic, and line breaks."""
    escaped = html.escape(str(text))
    escaped = re.sub(r"\*\*(.+?)\*\*", r"<strong>\1</strong>", escaped)
    escaped = re.sub(r"\*(.+?)\*", r"<em>\1</em>", escaped)
    return escaped.replace("\n", "<br>")


_render_html(CUSTOM_CSS)


# ------------------------------------------------------------------
# Helpers
# ------------------------------------------------------------------
def _aqi_badge(aqi_val: float) -> Tuple[str, str]:
    if aqi_val <= 50:
        return "Good", "badge-good"
    if aqi_val <= 100:
        return "Moderate", "badge-moderate"
    if aqi_val <= 150:
        return "Sensitive", "badge-high"
    if aqi_val <= 200:
        return "Unhealthy", "badge-high"
    return "Hazardous", "badge-critical"


def _render_empty_state(icon: str, title: str, description: str, command: str = "") -> None:
    cmd_html = f'<div class="empty-cmd">{command}</div>' if command else ""
    _render_html(f"""
        <div class="empty-state">
          <div class="empty-icon">{icon}</div>
          <div class="empty-title">{title}</div>
          <div class="empty-desc">{description}</div>
          {cmd_html}
        </div>
        """)


def _render_skeleton_grid(count: int = 6) -> None:
    cards = "".join('<div class="skeleton-card"></div>' for _ in range(count))
    st.markdown(f'<div class="kpi-grid">{cards}</div>', unsafe_allow_html=True)


def _plotly_layout(fig: go.Figure, title: str = "", height: int = 370) -> go.Figure:
    fig.update_layout(
        title=dict(text=title, font=dict(size=15, color="#f1f5f9")),
        paper_bgcolor="rgba(15, 23, 42, 0.55)",
        plot_bgcolor="rgba(15, 23, 42, 0.35)",
        font=dict(color="#cbd5e1", family="Inter, sans-serif"),
        margin=dict(l=18, r=18, t=46, b=18),
        height=height,
        xaxis=dict(gridcolor="rgba(148,163,184,0.12)"),
        yaxis=dict(gridcolor="rgba(148,163,184,0.12)"),
    )
    return fig


@st.cache_resource
def get_store() -> FeatureStoreClient:
    return FeatureStoreClient()


@st.cache_data(ttl=300, show_spinner=False)
def load_dashboard_data():
    store = get_store()
    features_df = store.read_dataframe(settings.fg_features_name, settings.fg_features_version)
    ledger_df = store.read_dataframe(settings.fg_forecast_ledger_name, settings.fg_forecast_ledger_version)
    calls_df = store.read_dataframe(settings.fg_agent_calls_name, settings.fg_agent_calls_version)
    failures_df = store.read_dataframe(settings.fg_agent_failures_name, settings.fg_agent_failures_version)
    drift_df = store.read_dataframe(settings.fg_drift_log_name, settings.fg_drift_log_version)

    state = {}
    state_path = ARTIFACTS_DIR / "latest_agent_state.json"
    if state_path.exists():
        state = json.loads(state_path.read_text(encoding="utf-8"))

    comp_df = pd.DataFrame()
    comp_path = MODELS_DIR / "model_comparison.csv"
    if comp_path.exists():
        comp_df = pd.read_csv(comp_path)

    eda_summary = {}
    eda_path = EDA_DIR / "eda_summary.json"
    if eda_path.exists():
        eda_summary = json.loads(eda_path.read_text(encoding="utf-8"))

    return features_df, ledger_df, calls_df, failures_df, drift_df, state, comp_df, eda_summary


# ------------------------------------------------------------------
# Sidebar & Optimistic Refresh UX
# ------------------------------------------------------------------
store = get_store()
if "is_refreshing" not in st.session_state:
    st.session_state["is_refreshing"] = False

with st.sidebar:
    st.markdown("### 🌤️ AgentWeather")
    st.caption(f"**{settings.city_name}** · `{settings.latitude:.3f}, {settings.longitude:.3f}`")
    fs_badge = '<span class="badge badge-good">Hopsworks Connected</span>' if store.is_connected else '<span class="badge badge-moderate">Local Mirror</span>'
    llm_badge = f'<span class="badge badge-info">{settings.groq_model}</span>' if settings.has_groq else '<span class="badge badge-moderate">Template Fallback</span>'
    st.markdown(f"**Feature Store**<br>{fs_badge}", unsafe_allow_html=True)
    st.markdown(f"**LLM Engine**<br>{llm_badge}", unsafe_allow_html=True)
    st.markdown("---")
    if st.button("↻ Refresh Live Data", use_container_width=True, type="primary"):
        st.session_state["is_refreshing"] = True
        st.toast("Refreshing data...", icon="🔄")
        st.cache_data.clear()
        st.rerun()

# Show shimmer skeleton briefly during explicit optimistic refresh
placeholder = st.empty()
if st.session_state.get("is_refreshing"):
    with placeholder.container():
        _render_html("""
            <div class="hero-bar">
              <div>
                <p class="hero-title">Refreshing...</p>
                <p class="hero-sub">Loading latest forecasts and logs.</p>
              </div>
              <span class="live-pill"><span class="live-dot"></span>Syncing</span>
            </div>
            """)
        _render_skeleton_grid(6)
    time.sleep(0.35)
    st.session_state["is_refreshing"] = False
    placeholder.empty()

features_df, ledger_df, calls_df, failures_df, drift_df, agent_state, comp_df, eda_summary = load_dashboard_data()
summary = agent_state.get("forecast_summary", {})
last_run = agent_state.get("timestamp_utc", "")
last_run_label = f"Updated {last_run[:16].replace('T', ' ')} UTC" if last_run else "No runs yet"

# Hero Header
_render_html(f"""
    <div class="hero-bar">
      <div>
        <p class="hero-title">AgentWeather · {settings.city_name}</p>
        <p class="hero-sub">24-hour weather &amp; air quality forecast</p>
      </div>
      <span class="live-pill"><span class="live-dot"></span>{last_run_label}</span>
    </div>
    """)

# ------------------------------------------------------------------
# Main Navigation Tabs
# ------------------------------------------------------------------
tab_forecast, tab_agents, tab_eda, tab_drift = st.tabs(
    [
        "🌤️ 24h Forecast & Report",
        "🤖 Agent Activity & Alerts",
        "📊 EDA, Models & SHAP",
        "📡 Drift & Monitoring",
    ]
)

# ------------------------------------------------------------------
# TAB 1: 24-Hour Forecast & News-Style Report
# ------------------------------------------------------------------
with tab_forecast:
    if not summary:
        _render_empty_state(
            "🛰️",
            "No forecast yet",
            "Run backfill, training, and the hourly pipeline to populate forecasts and the report.",
            "python -m src.pipelines.feature_pipeline",
        )
    else:
        st.markdown("#### 24-Hour Ahead Metric Outlook")
        rp = summary.get("rain_probability", {})
        wd = summary.get("wind_direction_deg", {})

        card_specs = [
            ("aqi", "AQI (US EPA)", f"Range {summary.get('aqi', {}).get('min', '—')}–{summary.get('aqi', {}).get('max', '—')}", _aqi_badge(float(summary.get("aqi", {}).get("latest_24h", 0) or 0))),
            ("temperature_c", "Temperature", f"Range {summary.get('temperature_c', {}).get('min', '—')}–{summary.get('temperature_c', {}).get('max', '—')} °C", ("Thermal", "badge-info")),
            ("precipitation_mm", "Precipitation", f"Rain prob up to {rp.get('max', 0):.0f}%", ("Wet" if float(rp.get("max", 0) or 0) >= 50 else "Dry", "badge-info" if float(rp.get("max", 0) or 0) >= 50 else "badge-good")),
            ("humidity_pct", "Humidity", f"Range {summary.get('humidity_pct', {}).get('min', '—')}–{summary.get('humidity_pct', {}).get('max', '—')} %", ("RH", "badge-info")),
            ("uv_index", "UV Index", f"Peak {summary.get('uv_index', {}).get('max', '—')} UV", ("High" if float(summary.get("uv_index", {}).get("max", 0) or 0) >= 6 else "Safe", "badge-high" if float(summary.get("uv_index", {}).get("max", 0) or 0) >= 6 else "badge-good")),
            ("wind_speed_ms", "Wind", f"Dir {wd.get('compass', '—')} ({wd.get('latest_24h', '—')}°)", ("Windy" if float(summary.get("wind_speed_ms", {}).get("max", 0) or 0) >= 10.8 else "Calm", "badge-high" if float(summary.get("wind_speed_ms", {}).get("max", 0) or 0) >= 10.8 else "badge-good")),
        ]

        cards_html = []
        for idx, (key, title, extra, (badge_txt, badge_cls)) in enumerate(card_specs):
            info = summary.get(key, {})
            val = info.get("latest_24h", "—")
            unit = METRIC_UNITS.get(key, "")
            mdl = info.get("model_name", "champion")
            delay = idx * 45
            cards_html.append(
                f"""
                <div class="metric-card" style="animation-delay: {delay}ms;">
                  <div class="metric-top">
                    <span class="metric-label">{title}</span>
                    <span class="badge {badge_cls}">{badge_txt}</span>
                  </div>
                  <div class="metric-val">{val}<span class="metric-unit">{unit}</span></div>
                  <div class="metric-sub">{extra} · <span style="color:#94a3b8;">{mdl}</span></div>
                </div>
                """
            )
        _render_html(f'<div class="kpi-grid">{"".join(cards_html)}</div>')

        st.markdown("#### News-Style Weather Briefing")
        report_text = agent_state.get("weather_report", "")
        report_src = agent_state.get("report_source", "unknown")
        if report_text:
            src_badge = "badge-good" if report_src == "groq" else "badge-moderate"
            _render_html(f"""
                <div class="report-box">
                  <div style="margin-bottom:10px;">
                    <span class="badge {src_badge}">Source: {report_src.upper()}</span>
                    <span class="badge badge-info" style="margin-left:6px;">Run: {agent_state.get('run_id', 'n/a')}</span>
                  </div>
                  {_md_inline_to_html(report_text)}
                </div>
                """)
        else:
            _render_empty_state(
                "📰",
                "No report for this run",
                "The Weather Report Agent runs daily at 06:00 UTC or whenever a new hazard alert is triggered.",
            )

    st.markdown("#### 24-Hour Forecast Trajectory")
    if not ledger_df.empty:
        selected_metric = st.selectbox(
            "Choose a metric to inspect",
            TARGET_METRICS,
            format_func=lambda m: METRIC_DISPLAY_NAMES.get(m, m),
            key="fc_metric_sel",
        )
        latest_run = agent_state.get("run_id") or ledger_df["run_id"].iloc[-1]
        fc_sub = ledger_df[(ledger_df["metric"] == selected_metric) & (ledger_df["run_id"] == latest_run)].copy()
        if fc_sub.empty:
            fc_sub = ledger_df[ledger_df["metric"] == selected_metric].tail(24).copy()
        fc_sub["target_time"] = pd.to_datetime(fc_sub["target_time"], utc=True)
        fc_sub = fc_sub.sort_values("target_time")

        fig = go.Figure()
        fig.add_trace(
            go.Scatter(
                x=fc_sub["target_time"],
                y=fc_sub["forecast_value"],
                mode="lines+markers",
                name="Forecast",
                line=dict(color="#38bdf8", width=3, shape="spline"),
                marker=dict(size=6, color="#7dd3fc"),
                fill="tozeroy",
                fillcolor="rgba(56, 189, 248, 0.10)",
            )
        )
        _plotly_layout(
            fig,
            title=f"{METRIC_DISPLAY_NAMES.get(selected_metric, selected_metric)} — Next 24 Hours",
            height=360,
        )
        fig.update_xaxes(title_text="Target Time (UTC)")
        fig.update_yaxes(title_text=METRIC_UNITS.get(selected_metric, ""))
        st.plotly_chart(fig, use_container_width=True)
    else:
        _render_empty_state(
            "📈",
            "Forecast Ledger is empty",
            "Forecasts appear here after running the hourly pipeline.",
            "python -m src.pipelines.feature_pipeline",
        )

# ------------------------------------------------------------------
# TAB 2: Agent Activity & Alerts
# ------------------------------------------------------------------
with tab_agents:
    st.markdown("#### Active Hazard Alerts")
    alerts = agent_state.get("alerts", [])
    if not alerts:
        _render_empty_state(
            "✅",
            "No active alerts",
            "All six metrics are within safe thresholds for the next 24 hours.",
        )
    else:
        for alert in alerts:
            sev = alert.get("severity", "moderate")
            css_class = f"alert-{sev}" if sev in ("critical", "high", "moderate") else "alert-moderate"
            b_cls = f"badge-{sev}" if sev in ("critical", "high", "moderate") else "badge-moderate"
            metric_label = METRIC_DISPLAY_NAMES.get(alert.get("metric", ""), alert.get("metric", ""))
            _render_html(f"""
                <div class="alert-card {css_class}">
                  <div style="display:flex;justify-content:space-between;align-items:center;flex-wrap:wrap;gap:8px;">
                    <strong style="font-size:1.0rem;color:#f8fafc;">{metric_label} — {alert.get('reason', '')}</strong>
                    <span class="badge {b_cls}">{sev.upper()}</span>
                  </div>
                  <p style="margin:8px 0 0 0;color:#e2e8f0;font-size:0.9rem;">{alert.get('headline', '')}</p>
                  <div class="audience-grid">
                    <div class="audience-tile"><strong>👥 General Public</strong><br>{alert.get('general_public', '')}</div>
                    <div class="audience-tile"><strong>🫀 Sensitive Groups</strong><br>{alert.get('sensitive_groups', '')}</div>
                    <div class="audience-tile"><strong>👷 Outdoor Workers</strong><br>{alert.get('outdoor_workers', '')}</div>
                  </div>
                  <div style="margin-top:8px;font-size:0.74rem;color:#94a3b8;">Source: {alert.get('source', 'rule_template')}</div>
                </div>
                """)

    col_a, col_b = st.columns(2)
    with col_a:
        st.markdown("#### Agent Call Log (LLM Audit Trail)")
        if not calls_df.empty:
            show_cols = [c for c in ["timestamp", "agent_name", "model", "latency_ms", "status", "response"] if c in calls_df.columns]
            st.dataframe(
                calls_df.sort_values("timestamp", ascending=False)[show_cols].head(50),
                use_container_width=True,
                height=310,
            )
        else:
            _render_empty_state(
                "💬",
                "No LLM calls recorded yet",
                "Prompts, responses, latency, and status appear here after the pipeline runs.",
            )

    with col_b:
        st.markdown("#### Failed Agent Calls Log")
        if not failures_df.empty:
            show_cols = [c for c in ["timestamp", "agent_name", "error", "fallback_used"] if c in failures_df.columns]
            st.dataframe(
                failures_df.sort_values("timestamp", ascending=False)[show_cols].head(50),
                use_container_width=True,
                height=310,
            )
        else:
            _render_empty_state(
                "🛡️",
                "Zero failed agent calls",
                "No failed calls logged.",
            )

# ------------------------------------------------------------------
# TAB 3: EDA, Models & SHAP
# ------------------------------------------------------------------
with tab_eda:
    st.markdown("#### Model Family Comparison (Chronological Validation)")
    if not comp_df.empty:
        metric_filter = st.selectbox(
            "Filter by metric",
            ["All"] + TARGET_METRICS,
            format_func=lambda m: "All Metrics" if m == "All" else METRIC_DISPLAY_NAMES.get(m, m),
            key="comp_metric_sel",
        )
        view_df = comp_df if metric_filter == "All" else comp_df[comp_df["metric"] == metric_filter]
        st.dataframe(
            view_df.sort_values(["metric", "rmse"]),
            use_container_width=True,
            height=300,
        )
    else:
        _render_empty_state(
            "🧠",
            "No model benchmarks yet",
            "Run the training pipeline to compare Naive 24h, SARIMAX, Ridge, Random Forest, and PyTorch LSTM.",
            "python -m src.pipelines.training_pipeline",
        )

    st.markdown("#### SHAP Feature Explanations")
    shap_metric = st.selectbox(
        "Select metric to explain",
        TARGET_METRICS,
        format_func=lambda m: METRIC_DISPLAY_NAMES.get(m, m),
        key="shap_metric_sel",
    )
    shap_json_path = SHAP_DIR / f"shap_{shap_metric}.json"
    if shap_json_path.exists():
        shap_data = json.loads(shap_json_path.read_text(encoding="utf-8"))
        top_feats = pd.DataFrame(shap_data["top_features"])
        fig_shap = px.bar(
            top_feats.iloc[::-1],
            x="mean_abs_shap",
            y="feature",
            orientation="h",
            labels={"mean_abs_shap": "Mean |SHAP value|", "feature": "Feature"},
            color="mean_abs_shap",
            color_continuous_scale="Tealgrn",
        )
        _plotly_layout(
            fig_shap,
            title=f"Top SHAP Drivers — {METRIC_DISPLAY_NAMES.get(shap_metric, shap_metric)}",
            height=410,
        )
        fig_shap.update_layout(showlegend=False, coloraxis_showscale=False)
        st.plotly_chart(fig_shap, use_container_width=True)
    else:
        _render_empty_state(
            "🔍",
            "SHAP explanation not generated",
            "Training computes TreeExplainer feature impacts automatically for every metric.",
            "python -m src.pipelines.training_pipeline",
        )

    st.markdown("#### Exploratory Data Analysis (EDA)")
    if eda_summary:
        eda_html = f"""
        <div class="kpi-grid">
          <div class="metric-card">
            <div class="metric-label">Hourly Observations</div>
            <div class="metric-val">{eda_summary.get('row_count', 0):,}</div>
            <div class="metric-sub">Aligned UTC time series</div>
          </div>
          <div class="metric-card">
            <div class="metric-label">Imputed Fields</div>
            <div class="metric-val">{eda_summary.get('imputed_fields_total', 0):,}</div>
            <div class="metric-sub">Filled via imputation</div>
          </div>
          <div class="metric-card">
            <div class="metric-label">Coverage End</div>
            <div class="metric-val" style="font-size:1.45rem;">{str(eda_summary.get('end_time', '—'))[:10]}</div>
            <div class="metric-sub">From {str(eda_summary.get('start_time', '—'))[:10]}</div>
          </div>
        </div>
        """
        _render_html(eda_html)

        corr_df = pd.DataFrame(eda_summary.get("correlation_matrix", {}))
        if not corr_df.empty:
            fig_corr = px.imshow(
                corr_df,
                text_auto=".2f",
                color_continuous_scale="RdBu_r",
                zmin=-1,
                zmax=1,
            )
            _plotly_layout(fig_corr, title="Correlation Matrix Across Core Metrics", height=420)
            st.plotly_chart(fig_corr, use_container_width=True)

        diurnal_df = pd.DataFrame(eda_summary.get("diurnal_profile", []))
        if not diurnal_df.empty:
            d_metric = st.selectbox(
                "Diurnal hourly cycle",
                [c for c in TARGET_METRICS if c in diurnal_df.columns],
                format_func=lambda m: METRIC_DISPLAY_NAMES.get(m, m),
                key="diurnal_sel",
            )
            fig_diu = px.line(diurnal_df, x="hour", y=d_metric, markers=True)
            fig_diu.update_traces(line=dict(color="#38bdf8", width=3, shape="spline"))
            _plotly_layout(
                fig_diu,
                title=f"Average Diurnal Profile (UTC Hour) — {METRIC_DISPLAY_NAMES.get(d_metric, d_metric)}",
                height=340,
            )
            st.plotly_chart(fig_diu, use_container_width=True)
    else:
        _render_empty_state(
            "📊",
            "EDA summary not generated yet",
            "Run the EDA script to generate correlation and hourly cycle charts.",
            "python -m src.eda.run_eda",
        )

# ------------------------------------------------------------------
# TAB 4: Drift & Monitoring
# ------------------------------------------------------------------
with tab_drift:
    drift_detected = agent_state.get("drift_detected", False)
    retrain_triggered = agent_state.get("retrain_triggered", False)
    drift_badge = ("DRIFT ALERT", "badge-critical") if drift_detected else ("Healthy", "badge-good")
    retrain_badge = ("Dispatched", "badge-high") if retrain_triggered else ("Idle", "badge-info")

    _render_html(f"""
        <div class="kpi-grid">
          <div class="metric-card">
            <div class="metric-top"><span class="metric-label">Drift Status</span><span class="badge {drift_badge[1]}">{drift_badge[0]}</span></div>
            <div class="metric-val" style="font-size:1.5rem;">{"Action Needed" if drift_detected else "Within Bounds"}</div>
            <div class="metric-sub">PSI ≥ {settings.data_drift_psi_threshold} · MAE ratio ≥ {settings.model_drift_mae_ratio_threshold}</div>
          </div>
          <div class="metric-card">
            <div class="metric-top"><span class="metric-label">Retraining Job</span><span class="badge {retrain_badge[1]}">{retrain_badge[0]}</span></div>
            <div class="metric-val" style="font-size:1.5rem;">{"Triggered" if retrain_triggered else "Standby"}</div>
            <div class="metric-sub">GitHub Actions workflow_dispatch</div>
          </div>
          <div class="metric-card">
            <div class="metric-top"><span class="metric-label">Logged Events</span><span class="badge badge-info">Audit</span></div>
            <div class="metric-val">{len(drift_df):,}</div>
            <div class="metric-sub">Data &amp; model drift checks stored</div>
          </div>
        </div>
        """)

    st.markdown("#### Drift Scores & Events Log")
    if not drift_df.empty:
        latest_drift = drift_df.sort_values("timestamp", ascending=False)
        fig_drift = px.bar(
            latest_drift.head(24),
            x="metric",
            y="score",
            color="drift_type",
            barmode="group",
            color_discrete_sequence=["#38bdf8", "#a78bfa"],
        )
        _plotly_layout(
            fig_drift,
            title="Recent Drift Scores (PSI for Data Drift, MAE Ratio for Model Drift)",
            height=360,
        )
        st.plotly_chart(fig_drift, use_container_width=True)
        st.dataframe(latest_drift.head(50), use_container_width=True, height=280)
    else:
        _render_empty_state(
            "📡",
            "No drift events yet",
            "The Drift Agent evaluates live vs. training distributions (PSI & KS-test) and realized error ratios on each hourly run.",
            "python -m src.pipelines.feature_pipeline",
        )

    st.markdown("#### Forecast Ledger History")
    if not ledger_df.empty:
        st.dataframe(ledger_df.sort_values("timestamp", ascending=False).head(100), use_container_width=True, height=300)
    else:
        _render_empty_state(
            "📒",
            "No forecasts recorded yet",
            "Model forecasts are logged here on each run.",
        )
