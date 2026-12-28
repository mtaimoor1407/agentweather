# AgentWeather — Technical Report

## 1. Executive Summary
AgentWeather is a serverless, end-to-end machine learning and agentic AI system that forecasts six weather and air-quality metrics **24 hours ahead** for **Lahore, Pakistan**: AQI, Temperature (°C), Precipitation (mm/h) & Rain Probability (%), Humidity (%), UV Index, and Wind (Speed m/s & Direction °/compass). It automates hourly data collection, daily and drift-triggered training, SHAP model explainability, LangGraph multi-agent orchestration, audit logging, and public dashboard delivery via Streamlit.

## 2. Data Sources & Multi-Source Fusion
To balance accuracy, coverage, and free-tier constraints, three APIs are fused onto an aligned UTC hourly grid:

| Source | Role | Strengths | Limitations |
|---|---|---|---|
| **OpenWeather API** | Live weather & pollutants | Fast current weather & gas/particulate readings | Free tier excludes historical archive & UV Index |
| **AQICN API** | Live station US EPA AQI | Ground-station PM2.5/AQI readings in Lahore | Single station occasionally reports missing fields |
| **Open-Meteo API** | Live UV + free historical backfill | Keyless hourly archive + UV + air quality for 180+ days | Archive API lags ~2–5 days behind real time |

**Fusion rules** (`src/ingestion/fusion.py`):
- Continuous meteorological variables (temperature, humidity, pressure, wind speed, clouds, precipitation) are averaged across available sources.
- Wind direction uses a **circular mean** (`sin`/`cos` → `atan2`) to eliminate 0°/360° wraparound artifacts.
- UV Index uses Open-Meteo as primary source.
- AQI uses strict priority: **AQICN ground station → Open-Meteo US AQI → computed US EPA AQI** from PM2.5/PM10 breakpoints.

## 3. Imputation & Feature Engineering
**Missing-value imputation** (`src/features/engineering.py`):
1. Reindex to a strict hourly UTC timeline so missing API runs surface explicitly.
2. Continuous sensors: time-based linear interpolation (gaps ≤ 6h), forward-fill (≤ 6h), backward-fill (≤ 3h), then diurnal hour-of-day median fallback.
3. Precipitation: short interpolation (≤ 2h), remaining gaps filled with `0.0`.
4. UV Index: diurnal hour-of-day median so nighttime hours never leak daytime UV.
5. Every row records `imputed_fields_count` for data-quality monitoring.

**Engineered features**:
- Cyclical temporal encodings (`hour`, `day_of_week`, `month` as `sin`/`cos`), `is_weekend`, `is_daytime`.
- Circular wind encodings (`wind_dir_sin`, `wind_dir_cos`).
- Domain features: `pm_ratio` (`PM2.5 / (PM10 + 1)`), Magnus `dew_point_c`, and `discomfort_index`.
- Lags (`1h`, `6h`, `24h`), rolling stats (`6h mean`, `24h mean`, `24h std`), and deltas (`1h`, `3h`) for all six metrics.
- **Target shifting**: Every target column is shifted `-24` hours so features at time `t` predict conditions at `t + 24h`. The newest 24 hours remain unlabeled and are strictly reserved for live forecasting.

## 4. Modeling Strategy & Evaluation
To avoid data leakage, all splits are **strictly chronological** (oldest 80% train, newest 20% validation). Each metric is evaluated with **RMSE**, **MAE**, and **R²** against a **naive 24-hour persistence baseline** across three distinct model families:

1. **Statistical**: `SARIMAX(1,0,1)` with cyclical diurnal/monthly exogenous terms.
2. **Classical ML**: Standardized `Ridge` regression & `RandomForestRegressor` (plus `RandomForestClassifier` for `rain_probability` and circular `sin`/`cos` RF regressors for wind direction).
3. **Deep Learning**: 2-layer PyTorch `LSTM` trained on 12-hour sliding windows with gradient clipping.

**Promotion rule**: A challenger model replaces the stored champion in the Hopsworks Model Registry **only when its validation RMSE strictly improves** over the incumbent.

## 5. Explainability (SHAP)
`src/models/explainability.py` computes `shap.TreeExplainer` values on the validation slice for each metric's Random Forest model (with automatic fallback to `feature_importances_` if SHAP encounters an environment issue). Outputs are stored as both JSON (interactive Plotly bar chart in Streamlit) and PNG backups in `artifacts/shap/`.

## 6. Agentic Layer (LangGraph) & Monitoring
All four agents execute inside **one compiled LangGraph `StateGraph`** (`src/agents/graph.py`):
1. **Forecast Agent**: Loads latest features & champion models, generates 24-hour forecasts for all six metrics, and writes every row to the **Forecast Ledger**.
2. **Alert Agent**: Applies fixed hazard rules (`src/agents/alert_rules.py`) across all six metrics and drafts tailored advisories for the **general public**, **sensitive groups**, and **outdoor workers** via Groq LLM with strict JSON validation and deterministic fallbacks.
3. **Weather Report Agent**: Writes a news-style 24-hour briefing daily (06:00 UTC) and whenever a new alert triggers, with a deterministic template fallback.
4. **Drift Agent**: Detects **data drift** (PSI ≥ 0.25 or KS p < 0.01 with PSI ≥ 0.15) and **model drift** (recent realized MAE / validation MAE ≥ 1.35), logs events to the **Drift Log**, and dispatches GitHub Actions retraining via `workflow_dispatch`.

**LLM Audit & Failure Handling**: Every LLM call records prompt, response, latency (ms), model, and status in the **Agent Call Log**. Any missing key, API timeout, rate limit, or malformed JSON is recorded in the **Agent Failure Log** while keeping the pipeline operational via deterministic templates.

## 7. Known Issues & Engineering Fixes
- **OpenWeather free-tier historical/UV gap**: Solved by pairing OpenWeather/AQICN live feeds with Open-Meteo's free archive & UV endpoints.
- **Open-Meteo archive 2–5 day lag**: `OpenMeteoClient.fetch_historical()` automatically splits requests between the archive API (older dates) and the forecast API (most recent 5 days).
- **Circular wind direction error**: Averaging 350° and 10° arithmetically yields 180° (wrong!). Replaced with `sin`/`cos` circular averaging and separate `wind_dir_sin`/`wind_dir_cos` target regressors.
- **Dry-period single-class rain target**: Handled via `SafeClassifierWrapper` so `predict_proba` never crashes when a training slice has zero rain events.
- **LLM reliability & Groq model deprecation**: On August 16, 2026, Groq retired `llama-3.1-8b-instant` for free/developer-tier accounts, causing live 404 `model_not_found` errors in initial testing. Our `LoggedLLMClient` caught both failures, logged them cleanly in the Agent Failure Log, and served deterministic fallback alerts/reports without breaking the pipeline. Migrated the default model to `openai/gpt-oss-20b` (Groq's recommended free-tier replacement).

## 8. CI/CD Automation & Dashboard Results
- **Hourly pipeline** (`.github/workflows/hourly_pipeline.yml`): Runs on cron `0 * * * *` to ingest, fuse, store features, and execute the LangGraph workflow.
- **Training pipeline** (`.github/workflows/training_pipeline.yml`): Runs daily (`0 2 * * *`) and on `workflow_dispatch` when triggered by the Drift Agent.
- *Post-deployment note*: Populate exact RMSE/MAE/R² tables from `artifacts/models/model_comparison.csv` and live screenshot observations after running your first full 180-day backfill and training run with live Hopsworks & Groq credentials.
