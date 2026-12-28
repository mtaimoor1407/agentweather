"""SHAP explainability artifact generator for tabular forecasting models."""

from __future__ import annotations

import json
import logging
from pathlib import Path
from typing import Dict, List

import matplotlib
import numpy as np
import pandas as pd

matplotlib.use("Agg")
import matplotlib.pyplot as plt

from src.config import METRIC_DISPLAY_NAMES, SHAP_DIR

logger = logging.getLogger(__name__)


def compute_and_save_shap(
    metric: str,
    rf_pipeline,
    X_sample: pd.DataFrame,
    out_dir: Path = SHAP_DIR,
    max_samples: int = 200,
    top_k: int = 12,
) -> Dict[str, List[Dict[str, float]]]:
    """Compute SHAP values using TreeExplainer on the Random Forest pipeline."""
    out_dir.mkdir(parents=True, exist_ok=True)
    sample = X_sample.tail(max_samples).copy()
    feature_names = list(sample.columns)

    try:
        import shap

        imputer = rf_pipeline.named_steps["imputer"]
        rf_model = rf_pipeline.named_steps["model"]
        X_imp = imputer.transform(sample)
        explainer = shap.TreeExplainer(rf_model)
        shap_vals = explainer.shap_values(X_imp)
        mean_abs = np.abs(shap_vals).mean(axis=0)
    except Exception as exc:
        logger.warning("SHAP TreeExplainer failed for %s (%s); falling back to RF feature_importances_.", metric, exc)
        rf_model = rf_pipeline.named_steps["model"]
        mean_abs = np.asarray(rf_model.feature_importances_, dtype=float)

    order = np.argsort(mean_abs)[::-1][:top_k]
    top_features = [
        {"feature": feature_names[i], "mean_abs_shap": round(float(mean_abs[i]), 5)}
        for i in order
    ]

    # Save JSON summary for interactive Plotly chart in Streamlit
    json_path = out_dir / f"shap_{metric}.json"
    json_path.write_text(
        json.dumps({"metric": metric, "top_features": top_features}, indent=2),
        encoding="utf-8",
    )

    # Save static PNG bar plot as backup artifact
    fig, ax = plt.subplots(figsize=(7.5, 4.5))
    labels = [f["feature"] for f in reversed(top_features)]
    vals = [f["mean_abs_shap"] for f in reversed(top_features)]
    ax.barh(labels, vals, color="#2563eb")
    title = METRIC_DISPLAY_NAMES.get(metric, metric)
    ax.set_title(f"SHAP Feature Importance — {title}")
    ax.set_xlabel("Mean |SHAP value| (impact on 24h forecast)")
    fig.tight_layout()
    fig.savefig(out_dir / f"shap_{metric}.png", dpi=140)
    plt.close(fig)

    return {"metric": metric, "top_features": top_features}
