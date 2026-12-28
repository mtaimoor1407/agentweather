# AgentWeather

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

## Repository Layout

- `src/ingestion/` — OpenWeather, AQICN, Open-Meteo clients and multi-source fusion + US EPA AQI calculator.
- `src/features/` — Documented imputation pipeline, cyclical/lag/rolling/delta feature engineering, 24h target shifting, and Hopsworks Feature Store + local mirror adapter.
- `src/models/` — Naive 24h baseline, SARIMAX, Ridge, Random Forest (plus rain classifier), PyTorch LSTM, chronological evaluation, and SHAP explainability.
- `src/monitoring/` — PSI & KS-test data drift, MAE-ratio model drift, and persistent Forecast/Agent/Failure/Drift ledgers.
- `src/agents/` — Single LangGraph `StateGraph` coordinating `forecast_agent`, `alert_agent`, `report_agent`, and `drift_agent` with Groq LLM + safe fallbacks.
- `src/pipelines/` — CLI entrypoints: `backfill.py`, `feature_pipeline.py`, `training_pipeline.py`.
- `app/streamlit_app.py` — 4-tab Streamlit dashboard.
- `.github/workflows/` — Automated hourly ingestion/agent workflow and daily/drift-triggered training workflow.
- `docs/REPORT.md` — Full technical report covering data sources, imputation, models, issues/fixes, and agent monitoring.

## Quickstart (Local)

```bash
python -m venv venv
venv\Scripts\activate      # Windows (or `source venv/bin/activate` on Linux/macOS)
pip install -r requirements.txt
```

Copy `env_template.txt` to `.env` and fill in your API keys (`OPENWEATHER_API_KEY`, `AQICN_API_TOKEN`, `HOPSWORKS_API_KEY`, `HOPSWORKS_PROJECT`, `GROQ_API_KEY`).

Run the end-to-end flow:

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

## GitHub Actions & Deployment

1. Add these **Repository Secrets** under *Settings → Secrets and variables → Actions*:
   - `CITY_NAME`, `LATITUDE`, `LONGITUDE`, `TIMEZONE`
   - `OPENWEATHER_API_KEY`, `AQICN_API_TOKEN`
   - `HOPSWORKS_API_KEY`, `HOPSWORKS_PROJECT`
   - `GROQ_API_KEY`
   - `GITHUB_ACTIONS_TOKEN` (fine-grained PAT with `actions: write` for drift-triggered retraining)
2. Deploy `app/streamlit_app.py` on **Streamlit Community Cloud** (free):
   - Connect your GitHub repo and set the main file path to `app/streamlit_app.py`.
   - Paste the same secrets into *App Settings → Secrets*.
   - Update the live dashboard URL below once deployed:
     - **Deployed Dashboard URL:** _Add your Streamlit Cloud URL here after deployment_

## License & Credits

Developed for the **10Pearls AI/ML Internship**. Data powered by [OpenWeather](https://openweathermap.org/api), [AQICN](https://aqicn.org/api/), and [Open-Meteo](https://open-meteo.com/).
