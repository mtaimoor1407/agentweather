# AgentWeather — Technical Report

- **Live Deployed Dashboard:** [https://agentweather-forecast-lahore.streamlit.app/](https://agentweather-forecast-lahore.streamlit.app/)
- **GitHub Repository:** [https://github.com/mtaimoor1407/agentweather](https://github.com/mtaimoor1407/agentweather)
- **Target Location:** Lahore, Pakistan (`31.5204, 74.3587`, `Asia/Karachi`)
- **Report Date:** December 28, 2026

---

## 1. Executive Summary
AgentWeather is a serverless, end-to-end machine learning and agentic forecasting system that predicts six weather and air-quality metrics **24 hours ahead**: **AQI (US EPA)**, **Temperature (°C)**, **Precipitation (mm/h) & Rain Probability (%)**, **Humidity (%)**, **UV Index**, and **Wind (Speed m/s & Direction °/compass)**.

The system integrates automated hourly ingestion via GitHub Actions, a Hopsworks Feature Store and Model Registry, multi-family model benchmarking (`Naive 24h`, `SARIMAX`, `Ridge`, `Random Forest`, and `PyTorch LSTM`), `SHAP` explainability, a 4-node **LangGraph** orchestration layer powered by Groq (`openai/gpt-oss-20b`) with deterministic fallbacks, persistent audit/failure/drift ledgers, and a publicly deployed dark-theme **Streamlit** dashboard.

---

## 2. Data Sources & Multi-Source Fusion
To balance sensor accuracy, historical depth, and free-tier availability, three complementary APIs are fused onto an aligned hourly UTC grid:

| Source | Role | Strengths | Limitations |
|---|---|---|---|
| **OpenWeather API** | Live weather & pollutants | Fast current weather and gas/particulate readings | Free tier excludes historical archive and UV Index |
| **AQICN API** | Live station US EPA AQI | Ground-station PM2.5/AQI readings for Lahore | Single station occasionally omits individual fields |
| **Open-Meteo API** | Live UV + free historical backfill | Keyless hourly archive, UV Index, and air quality (180+ days) | Archive API lags ~2–5 days behind real time |

**Fusion rules (`src/ingestion/fusion.py`):**
- All observations are floored to the UTC top-of-hour (`timestamp`).
- Continuous meteorological variables (temperature, humidity, pressure, wind speed, clouds, precipitation) are averaged across available sources.
- Wind direction uses a **circular mean** (`sin`/`cos` → `atan2`) to eliminate 0°/360° wraparound errors (e.g., averaging 350° and 10° yields 0°, not 180°).
- UV Index uses Open-Meteo as the primary source.
- AQI follows strict priority: **AQICN ground station → Open-Meteo US AQI → computed US EPA AQI** from PM2.5 and PM10 breakpoints.

---

## 3. Imputation & Feature Engineering
**Dataset summary:** `4,344` hourly aligned records covering **180 days** ending `2026-12-28`, processed through `src/features/engineering.py`.

**Documented missing-value imputation strategy:**
1. Reindex onto a strict hourly UTC timeline so missing API runs appear explicitly as gaps.
2. Continuous meteorological and pollutant variables: time-based linear interpolation (gaps ≤ 6h), forward-fill (≤ 6h), backward-fill (≤ 3h), then diurnal hour-of-day median fallback.
3. Precipitation (`precipitation_mm`): short interpolation (≤ 2h), remaining gaps filled with `0.0` (dry default).
4. UV Index (`uv_index`): diurnal hour-of-day median so nighttime hours never leak daytime radiation.
5. Every row records `imputed_fields_count` for ongoing data-quality visibility.

**Engineered features:**
- Cyclical temporal encodings (`hour`, `day_of_week`, `month` via `sin`/`cos`), `is_weekend`, `is_daytime`.
- Circular wind encodings (`wind_dir_sin`, `wind_dir_cos`).
- Domain features: `pm_ratio` (`PM2.5 / (PM10 + 1)`), Magnus `dew_point_c`, and `discomfort_index`.
- Temporal lags (`1h`, `6h`, `24h`), rolling stats (`6h mean`, `24h mean`, `24h std`), and deltas (`1h`, `3h`) for all six metrics.
- **Target shifting:** Every target column is shifted `-24` hours so features at time `t` predict conditions at `t + 24h`. The newest 24 hours remain unlabeled and are reserved strictly for live forecasting.

---

## 4. Exploratory Data Analysis (EDA)
Exploratory analysis was run both programmatically (`src/eda/run_eda.py` → `artifacts/eda/eda_summary.json`) and via a standalone notebook (`notebooks/01_eda_weather_aqi.ipynb`). Key insights surfaced before modeling:
- **Strong diurnal seasonality** in temperature, humidity, and UV Index (UV peaks sharply near solar noon UTC and drops to 0.0 overnight).
- **Strong inverse correlation** between temperature and relative humidity across daily cycles.
- **Zero-inflated precipitation**, justifying a dedicated `SafeClassifierWrapper` Random Forest classifier for `rain_probability` alongside continuous `precipitation_mm` regression.
- **Winter AQI buildup** in Lahore, showing clear upward distribution shift from summer/monsoon months (July–September) into November–December.

---

## 5. Modeling Strategy & Full Benchmark Results
All experiments use a **strictly chronological 80/20 train/validation split** (zero shuffling, zero future leakage) and are compared against a **naive 24-hour persistence baseline** across three distinct model families:
1. **Statistical:** `SARIMAX(1,0,1)` with cyclical diurnal/monthly exogenous terms.
2. **Classical ML:** Standardized `Ridge` regression & `RandomForestRegressor` (plus `RandomForestClassifier` for `rain_probability` and circular `sin`/`cos` RF regressors for wind direction).
3. **Deep Learning:** 2-layer PyTorch `LSTM` trained on 12-hour sliding windows with gradient clipping.

**Promotion rule:** A challenger replaces the registered champion only when its validation **RMSE** strictly improves over the incumbent.

### Champion Summary (Selected on Validation RMSE)
| Metric | Champion Model | RMSE | MAE | R² | Baseline (`naive_24h`) RMSE | Beat Baseline? |
|---|---|---:|---:|---:|---:|---|
| **AQI (US EPA)** | `ridge` | **38.3390** | 27.6796 | 0.5832 | 54.3104 | Yes (-29.4%) |
| **Temperature (°C)** | `naive_24h` | **1.3578** | 0.9742 | 0.8652 | 1.3578 | Tied (Baseline) |
| **Precipitation (mm/h)** | `lstm_pytorch` | **0.4055** | 0.0724 | -0.0226 | 0.5591 | Yes (-27.5%) |
| **Humidity (%)** | `naive_24h` | **7.9995** | 5.5359 | 0.6731 | 7.9995 | Tied (Baseline) |
| **UV Index** | `random_forest` | **0.1224** | 0.0175 | 0.9905 | 0.1506 | Yes (-18.7%) |
| **Wind Speed (m/s)** | `ridge` | **0.6207** | 0.5094 | -0.0788 | 0.7125 | Yes (-12.9%) |

### Full Validation Comparison Across All 5 Models (30 Runs)
| Metric | Model | RMSE | MAE | R² |
|---|---|---:|---:|---:|
| `aqi` | `ridge` | 38.3390 | 27.6796 | 0.5832 |
| `aqi` | `random_forest` | 52.5852 | 39.5673 | 0.2159 |
| `aqi` | `naive_24h` | 54.3104 | 37.9884 | 0.1637 |
| `aqi` | `lstm_pytorch` | 59.0375 | 44.7119 | 0.0117 |
| `aqi` | `sarimax` | 86.8027 | 67.4343 | -1.1364 |
| `temperature_c` | `naive_24h` | 1.3578 | 0.9742 | 0.8652 |
| `temperature_c` | `random_forest` | 1.9314 | 1.3231 | 0.7272 |
| `temperature_c` | `ridge` | 1.9635 | 1.5729 | 0.7181 |
| `temperature_c` | `sarimax` | 3.1361 | 2.6120 | 0.2808 |
| `temperature_c` | `lstm_pytorch` | 4.3921 | 3.7087 | -0.4107 |
| `precipitation_mm` | `lstm_pytorch` | 0.4055 | 0.0724 | -0.0226 |
| `precipitation_mm` | `sarimax` | 0.4065 | 0.0659 | -0.0273 |
| `precipitation_mm` | `random_forest` | 0.4955 | 0.1961 | -0.5270 |
| `precipitation_mm` | `ridge` | 0.5465 | 0.2887 | -0.8570 |
| `precipitation_mm` | `naive_24h` | 0.5591 | 0.1199 | -0.9439 |
| `humidity_pct` | `naive_24h` | 7.9995 | 5.5359 | 0.6731 |
| `humidity_pct` | `random_forest` | 8.9789 | 6.6544 | 0.5881 |
| `humidity_pct` | `ridge` | 14.5278 | 11.7838 | -0.0783 |
| `humidity_pct` | `lstm_pytorch` | 19.6240 | 17.1452 | -0.9675 |
| `humidity_pct` | `sarimax` | 30.2621 | 26.5213 | -3.6788 |
| `uv_index` | `random_forest` | 0.1224 | 0.0175 | 0.9905 |
| `uv_index` | `ridge` | 0.1252 | 0.0256 | 0.9901 |
| `uv_index` | `naive_24h` | 0.1506 | 0.0218 | 0.9857 |
| `uv_index` | `lstm_pytorch` | 0.1850 | 0.0949 | 0.9784 |
| `uv_index` | `sarimax` | 0.7376 | 0.6387 | 0.6559 |
| `wind_speed_ms` | `ridge` | 0.6207 | 0.5094 | -0.0788 |
| `wind_speed_ms` | `sarimax` | 0.6676 | 0.5436 | -0.2479 |
| `wind_speed_ms` | `naive_24h` | 0.7125 | 0.5527 | -0.4217 |
| `wind_speed_ms` | `lstm_pytorch` | 0.7668 | 0.6279 | -0.6466 |
| `wind_speed_ms` | `random_forest` | 0.8297 | 0.6580 | -0.9278 |

**Why `naive_24h` led on temperature and humidity:** The 180-day backfill runs from summer (July) into peak winter (late December), creating a sharp downward temperature shift and corresponding humidity shift in the final 20% validation window. Tree ensembles and standard linear regressors struggle to extrapolate beyond training ranges on non-stationary seasonal series; a full 365-day backfill or residual target formulation (`y(t+24) - y(t)`) is the recommended next iteration.

---

## 6. Model Explainability (SHAP)
`src/models/explainability.py` computes `shap.TreeExplainer` feature attributions on the validation slice for each metric's Random Forest model (with graceful fallback to `feature_importances_`). Both interactive JSON summaries and static PNG bar plots are committed under `artifacts/shap/` and surfaced in the Streamlit dashboard.

---

## 7. Agentic Layer (LangGraph), Audit Logs & Drift Monitoring
All four agents execute inside a single compiled **LangGraph `StateGraph`** (`src/agents/graph.py`):
1. **Forecast Agent:** Loads latest features and champion models, emits 24-hour predictions for all six metrics, and writes every row to the **Forecast Ledger**.
2. **Alert Agent:** Applies fixed hazard rules (`src/agents/alert_rules.py`) across all six metrics and drafts targeted guidance for the **general public**, **sensitive groups**, and **outdoor workers** via Groq LLM with strict JSON validation and template fallbacks.
3. **Weather Report Agent:** Produces one news-style 24-hour briefing daily (06:00 UTC) and whenever a new hazard alert fires, with a deterministic template fallback.
4. **Drift Agent:** Evaluates both **data drift** (`PSI ≥ 0.25` or `KS p < 0.01` with `PSI ≥ 0.15`) and **model drift** (recent realized MAE / validation MAE `≥ 1.35`), logs events to the **Drift Log**, and dispatches GitHub Actions retraining via `workflow_dispatch`.

### Real LLM Call & Failure Audit Log
| Timestamp (UTC) | Agent | Model | Latency (ms) | Status | Outcome |
|---|---|---|---:|---|---|
| `2026-12-28 10:26:42` | `alert_agent` | `llama-3.1-8b-instant` | 396.40 | `failed_fallback` | Caught Groq 404 deprecation; template alert served |
| `2026-12-28 10:26:42` | `weather_report_agent` | `llama-3.1-8b-instant` | 177.95 | `failed_fallback` | Caught Groq 404 deprecation; template briefing served |
| `2026-12-28 11:09:19` | `alert_agent` | `openai/gpt-oss-20b` | 1,014.88 | `success` | Structured JSON hazard alert generated |
| `2026-12-28 11:09:20` | `weather_report_agent` | `openai/gpt-oss-20b` | 882.01 | `success` | News-style 24h weather briefing generated |

### Real Drift Detection Results (`data_drift`, PSI threshold = 0.25)
Comparing the newest 48 hours (late December winter in Lahore) against the July–December reference window accurately flagged seasonal distribution shift:
- **Triggered retrain:** `aqi` (PSI `7.0365`), `temperature_c` (PSI `7.0429`), `humidity_pct` (PSI `1.6535`), `wind_speed_ms` (PSI `1.4954`).
- **Within bounds:** `precipitation_mm` (PSI `0.2010`), `uv_index` (PSI `0.0310`).
- **Model drift note:** `model_drift` (realized MAE vs validation MAE) activates automatically once 24+ hours of logged forecasts overlap with newly ingested ground-truth observations.

---

## 8. Engineering Issues & Fixes
- **OpenWeather free-tier historical/UV gap:** Resolved by fusing OpenWeather/AQICN live feeds with Open-Meteo's keyless archive and UV endpoints.
- **Open-Meteo archive lag (2–5 days):** `OpenMeteoClient.fetch_historical()` automatically splits requests between the Archive API and the Forecast API for recent days.
- **Circular wind direction averaging error:** Replaced naive arithmetic averaging with `sin`/`cos` circular averaging and separate `wind_dir_sin`/`wind_dir_cos` target regressors.
- **Dry-period single-class rain target:** Added `SafeClassifierWrapper` so `predict_proba` never crashes on rain-free training slices.
- **Groq model deprecation (`llama-3.1-8b-instant` 404):** Retired on August 16, 2026 for free/developer-tier accounts. `LoggedLLMClient` caught both errors cleanly and served fallback outputs while migrating the default model to `openai/gpt-oss-20b`.
- **Streamlit Cloud deployment gaps:** Added a `st.secrets` → `os.environ` bridge prior to importing `src.config`, un-ignored `model_comparison.csv`, `champion_metrics.json`, and the four tiny monitoring Parquet snapshots (`43.8 KB` total) for instant cloud rendering alongside live Hopsworks reads, and locked dark theme defaults in `.streamlit/config.toml`.
- **Streamlit HTML block parsing:** Routed all custom cards through `_render_html()` (strips leading indentation/blank lines) and `_md_inline_to_html()` (escapes LLM text safely) so Streamlit never renders indented HTML as code blocks.

---

## 9. Automated CI/CD & Public Deployment
- **Hourly Pipeline** (`.github/workflows/hourly_pipeline.yml`): Runs on cron `0 * * * *` to ingest live sources, fuse features, update the Feature Store, and execute the 4-node LangGraph workflow.
- **Daily / Drift-Triggered Training Pipeline** (`.github/workflows/training_pipeline.yml`): Runs on cron `0 2 * * *` and on `workflow_dispatch` when triggered by the Drift Agent.
- **Dashboard Deployment:** Hosted publicly on Streamlit Community Cloud at [https://agentweather-forecast-lahore.streamlit.app/](https://agentweather-forecast-lahore.streamlit.app/) with Python 3.12 and locked dark theme.

---

## 10. Limitations & Future Improvements
- **Extend backfill to 365+ days** so learned models observe a full winter-to-winter cycle and close the seasonal gap against `naive_24h` on temperature and humidity.
- **Adopt differenced residual targets** (`target = y(t+24) - y(t)`) for non-stationary variables so tree models generalize smoothly across seasonal shifts.
- **Hyperparameter tuning & ensembles:** Add walk-forward cross-validation and lightweight XGBoost/LightGBM blending alongside the current champion suite.
