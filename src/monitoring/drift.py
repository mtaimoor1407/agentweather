"""Data drift (PSI & KS-test) and model drift (error ratio) detectors."""

from __future__ import annotations

from typing import Any, Dict, List

import numpy as np
import pandas as pd
from scipy.stats import ks_2samp

from src.config import TARGET_METRICS, settings


def compute_psi(reference: np.ndarray, current: np.ndarray, bins: int = 10) -> float:
    """Compute Population Stability Index between reference and live distributions."""
    ref = np.asarray(reference, dtype=float)
    cur = np.asarray(current, dtype=float)
    ref = ref[np.isfinite(ref)]
    cur = cur[np.isfinite(cur)]
    if len(ref) < 20 or len(cur) < 10:
        return 0.0

    quantiles = np.linspace(0.0, 1.0, bins + 1)
    edges = np.unique(np.quantile(ref, quantiles))
    if len(edges) < 3:
        return 0.0
    edges[0] = -np.inf
    edges[-1] = np.inf

    ref_counts, _ = np.histogram(ref, bins=edges)
    cur_counts, _ = np.histogram(cur, bins=edges)
    eps = 1e-4
    ref_pct = np.maximum(ref_counts / max(len(ref), 1), eps)
    cur_pct = np.maximum(cur_counts / max(len(cur), 1), eps)
    psi = float(np.sum((cur_pct - ref_pct) * np.log(cur_pct / ref_pct)))
    return round(max(0.0, psi), 4)


def detect_data_drift(
    reference_df: pd.DataFrame,
    live_df: pd.DataFrame,
    metrics: List[str] = TARGET_METRICS,
    psi_threshold: float = settings.data_drift_psi_threshold,
    ks_alpha: float = settings.data_drift_ks_alpha,
) -> List[Dict[str, Any]]:
    """Run PSI and KS tests on live vs training distributions for each metric."""
    events: List[Dict[str, Any]] = []
    if reference_df.empty or live_df.empty:
        return events

    for metric in metrics:
        if metric not in reference_df.columns or metric not in live_df.columns:
            continue
        ref = reference_df[metric].dropna().to_numpy(dtype=float)
        cur = live_df[metric].dropna().to_numpy(dtype=float)
        if len(ref) < 20 or len(cur) < 10:
            continue

        psi = compute_psi(ref, cur)
        ks_stat, ks_p = ks_2samp(ref, cur)
        triggered = (psi >= psi_threshold) or (ks_p < ks_alpha and psi >= 0.15)
        events.append(
            {
                "metric": metric,
                "drift_type": "data_drift",
                "score": float(psi),
                "ks_stat": round(float(ks_stat), 4),
                "ks_pvalue": round(float(ks_p), 6),
                "threshold": float(psi_threshold),
                "detected": bool(triggered),
                "action_taken": "trigger_retrain" if triggered else "monitor",
            }
        )
    return events


def detect_model_drift(
    forecast_ledger_df: pd.DataFrame,
    observations_df: pd.DataFrame,
    validation_maes: Dict[str, float],
    metrics: List[str] = TARGET_METRICS,
    mae_ratio_threshold: float = settings.model_drift_mae_ratio_threshold,
) -> List[Dict[str, Any]]:
    """Compare realized recent forecast MAE against stored validation MAE."""
    events: List[Dict[str, Any]] = []
    if forecast_ledger_df.empty or observations_df.empty:
        return events

    obs = observations_df.copy()
    obs["timestamp"] = pd.to_datetime(obs["timestamp"], utc=True).dt.floor("h")
    fc = forecast_ledger_df.copy()
    fc["target_time"] = pd.to_datetime(fc["target_time"], utc=True).dt.floor("h")

    for metric in metrics:
        baseline_mae = validation_maes.get(metric)
        if baseline_mae is None or not np.isfinite(baseline_mae) or baseline_mae <= 1e-6:
            continue
        if metric not in obs.columns:
            continue

        sub = fc[fc["metric"] == metric].merge(
            obs[["timestamp", metric]].rename(columns={"timestamp": "target_time", metric: "actual"}),
            on="target_time",
            how="inner",
        )
        if len(sub) < 6:
            continue

        recent_mae = float(np.mean(np.abs(sub["actual"].to_numpy() - sub["forecast_value"].to_numpy())))
        ratio = round(recent_mae / baseline_mae, 4)
        triggered = ratio >= mae_ratio_threshold
        events.append(
            {
                "metric": metric,
                "drift_type": "model_drift",
                "score": ratio,
                "recent_mae": round(recent_mae, 4),
                "baseline_mae": round(float(baseline_mae), 4),
                "threshold": float(mae_ratio_threshold),
                "detected": bool(triggered),
                "action_taken": "trigger_retrain" if triggered else "monitor",
            }
        )
    return events
