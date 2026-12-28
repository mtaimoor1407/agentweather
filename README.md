# AgentWeather

> **Live Dashboard:** [https://agentweather-forecast-lahore.streamlit.app/](https://agentweather-forecast-lahore.streamlit.app/)  
> **Technical Report:** [PDF (`docs/AgentWeather_Technical_Report.pdf`)](docs/AgentWeather_Technical_Report.pdf) | [Markdown (`docs/REPORT.md`)](docs/REPORT.md)  
> **Repository:** [https://github.com/mtaimoor1407/agentweather](https://github.com/mtaimoor1407/agentweather)

End-to-end serverless weather & air-quality forecasting system predicting **six core metrics 24 hours ahead** for **Lahore, Pakistan** (configurable to any city):
- **AQI** (US EPA scale)
- **Temperature** (°C)
- **Precipitation** (mm/h) & **Rain Probability** (%)
- **Humidity** (%)
- **UV Index**
- **Wind** (Speed in m/s & Direction in ° / compass)

Built with **Hopsworks Feature Store & Model Registry**, **Scikit-learn**, **SARIMAX**, **PyTorch LSTM**, **SHAP**, a **4-node LangGraph Agent Layer** (Groq LLM + deterministic fallbacks), **GitHub Actions CI/CD**, and **Streamlit**.

## Architecture

```text
OpenWeather API  ─┐
AQICN API        ─┼─▶ Fusion & EPA AQI ─▶ Imputation & Feature Eng ─▶ Hopsworks Feature Store
Open-Meteo API   ─┘                                                          │
                                         ┌───────────────────────────────────┤
                                         ▼                                   ▼
                              Daily / Drift-Triggered Training    Hourly LangGraph Workflow
                           (Naive 24h vs SARIMAX vs Ridge vs RF    1. Forecast Agent ─▶ Ledger
                                 vs PyTorch LSTM + SHAP)           2. Alert Agent (3 audiences)
                                         │                         3. Weather Report Agent
                                         ▼                         4. Drift Agent (PSI/KS/MAE)
                             Hopsworks Model Registry                        │
                                                                             ▼
                                                                   Streamlit Dashboard
```

## Key Results Snapshot (Lahore, 180-Day Backfill)

- **4,344 hourly aligned observations** (`2026-07` to `2026-12`), chronological 80/20 train/validation split.
- **5 models evaluated** per metric across RMSE, MAE, and R² (`Naive 24h`, `SARIMAX`, `Ridge`, `Random Forest`, `PyTorch LSTM`).
- ML/DL models beat the 24-hour persistence baseline on **4 of 6 metrics**: **AQI** (`ridge`, RMSE `38.34` vs `54.31`), **UV Index** (`random_forest`, RMSE `0.122` vs `0.151`), **Wind Speed** (`ridge`, RMSE `0.621` vs `0.713`), and **Precipitation** (`lstm_pytorch`, RMSE `0.406` vs `0.559`).
- **Live LangGraph + Groq (`openai/gpt-oss-20b`)**: Verified end-to-end with full prompt/response/latency logging, real 404 deprecation failure capture, and deterministic template fallbacks.

## Repository Layout

- `src/ingestion/` — OpenWeather, AQICN, Open-Meteo clients, multi-source fusion, and US EPA AQI calculator.
- `src/features/` — Documented imputation pipeline, cyclical/lag/rolling/delta feature engineering, 24h target shifting, and Hopsworks Feature Store + local mirror adapter.
- `src/models/` — Naive 24h baseline, SARIMAX, Ridge, Random Forest (plus rain classifier), PyTorch LSTM, chronological evaluation, and SHAP explainability.
- `src/monitoring/` — PSI & KS-test data drift, MAE-ratio model drift, and persistent Forecast/Agent/Failure/Drift ledgers.
- `src/agents/` — Single LangGraph `StateGraph` coordinating `forecast_agent`, `alert_agent`, `report_agent`, and `drift_agent` with Groq LLM + safe fallbacks.
- `src/pipelines/` — CLI entrypoints: `backfill.py`, `feature_pipeline.py`, `training_pipeline.py`.
- `notebooks/01_eda_weather_aqi.ipynb` — Exploratory data analysis notebook covering all six metrics.
- `app/streamlit_app.py` — 4-tab Streamlit dashboard locked to dark theme via `.streamlit/config.toml`.
- `.github/workflows/` — Automated hourly ingestion/agent workflow and daily/drift-triggered training workflow.
- `docs/REPORT.md` — Full technical report with data sources, imputation, complete benchmark table, issues/fixes, and agent/drift monitoring.

## Quickstart (Local)

```bash
python -m venv venv
venv\Scripts\activate      # Windows (or `source venv/bin/activate` on Linux/macOS)
pip install -r requirements.txt
```

Configure `.env` with `OPENWEATHER_API_KEY`, `AQICN_API_TOKEN`, `HOPSWORKS_API_KEY`, `HOPSWORKS_PROJECT`, `GROQ_API_KEY`, and `GROQ_MODEL=openai/gpt-oss-20b`.

```bash
# 1. Backfill 180 days of historical hourly observations
python -m src.pipelines.backfill --days 180

# 2. Train all 5 model families, evaluate, register champion, and compute SHAP
python -m src.pipelines.training_pipeline

# 3. Generate EDA summary artifacts
python -m src.eda.run_eda

# 4. Run live ingestion + 4-agent LangGraph workflow
python -m src.pipelines.feature_pipeline

# 5. Launch dashboard
streamlit run app/streamlit_app.py
```

Run tests:

```bash
pytest -v
```

## License & Credits

Developed for the **10Pearls AI/ML Internship**. Data powered by [OpenWeather](https://openweathermap.org/api), [AQICN](https://aqicn.org/api/), and [Open-Meteo](https://open-meteo.com/).
