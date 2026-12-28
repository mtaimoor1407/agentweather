"""Hopsworks Feature Store & Model Registry adapter with local Parquet fallback.

In production (GitHub Actions / Streamlit Cloud), `HOPSWORKS_API_KEY` and
`HOPSWORKS_PROJECT` connect to Hopsworks Feature Store and Model Registry.
For offline local testing or development before credentials are provisioned,
data is cleanly mirrored to `data/*.parquet` and `artifacts/models/`.
"""

from __future__ import annotations

import json
import logging
from pathlib import Path
from typing import Any, Dict, Optional

import pandas as pd

from src.config import DATA_DIR, MODELS_DIR, settings

logger = logging.getLogger(__name__)


class FeatureStoreClient:
    """Unified interface for Hopsworks Feature Store & local mirror."""

    def __init__(self, use_hopsworks: Optional[bool] = None) -> None:
        self._want_hopsworks = settings.has_hopsworks if use_hopsworks is None else use_hopsworks
        self._project = None
        self._fs = None
        self._mr = None
        if self._want_hopsworks:
            self._connect()

    def _connect(self) -> None:
        try:
            import hopsworks

            self._project = hopsworks.login(
                api_key_value=settings.hopsworks_api_key,
                project=settings.hopsworks_project,
                host=settings.hopsworks_host,
            )
            self._fs = self._project.get_feature_store()
            self._mr = self._project.get_model_registry()
            logger.info("Connected to Hopsworks project '%s'.", settings.hopsworks_project)
        except Exception as exc:
            logger.warning("Hopsworks connection failed (%s); falling back to local mirror.", exc)
            self._fs = None
            self._mr = None

    @property
    def is_connected(self) -> bool:
        return self._fs is not None

    def _local_path(self, name: str) -> Path:
        return DATA_DIR / f"{name}.parquet"

    def upsert_dataframe(
        self,
        df: pd.DataFrame,
        name: str,
        version: int = 1,
        primary_key: Optional[list[str]] = None,
        event_time: Optional[str] = "timestamp",
        description: str = "",
    ) -> None:
        """Persist DataFrame to local mirror and (when configured) Hopsworks Feature Group."""
        if df is None or df.empty:
            logger.info("Skipping empty upsert for '%s'.", name)
            return

        pk = primary_key or ["timestamp"]
        out = df.copy()
        if event_time and event_time in out.columns:
            out[event_time] = pd.to_datetime(out[event_time], utc=True)

        # Always keep local mirror updated (deduplicating on primary key)
        local_file = self._local_path(name)
        if local_file.exists():
            try:
                existing = pd.read_parquet(local_file)
                if event_time and event_time in existing.columns:
                    existing[event_time] = pd.to_datetime(existing[event_time], utc=True)
                out_merged = pd.concat([existing, out], ignore_index=True)
                dedup_cols = [c for c in pk if c in out_merged.columns]
                if dedup_cols:
                    out_merged = out_merged.drop_duplicates(subset=dedup_cols, keep="last")
                if event_time and event_time in out_merged.columns:
                    out_merged = out_merged.sort_values(event_time)
                out_merged = out_merged.reset_index(drop=True)
            except Exception as exc:
                logger.warning("Failed reading existing local parquet %s: %s", local_file, exc)
                out_merged = out.reset_index(drop=True)
        else:
            out_merged = out.reset_index(drop=True)

        out_merged.to_parquet(local_file, index=False)
        logger.info("Saved %d rows locally to %s", len(out_merged), local_file.name)

        # Write to Hopsworks Feature Store when connected
        if self._fs is not None:
            try:
                fg = self._fs.get_or_create_feature_group(
                    name=name,
                    version=version,
                    primary_key=pk,
                    event_time=event_time if event_time in out.columns else None,
                    description=description,
                    online_enabled=False,
                )
                fg.insert(out, write_options={"wait_for_job": False})
                logger.info("Inserted %d rows into Hopsworks FG '%s' v%d.", len(out), name, version)
            except Exception as exc:
                logger.warning("Hopsworks insert failed for '%s': %s", name, exc)

    def read_dataframe(self, name: str, version: int = 1) -> pd.DataFrame:
        """Read DataFrame from Hopsworks Feature Store, falling back to local mirror."""
        if self._fs is not None:
            try:
                fg = self._fs.get_feature_group(name=name, version=version)
                df = fg.read()
                if df is not None and not df.empty:
                    if "timestamp" in df.columns:
                        df["timestamp"] = pd.to_datetime(df["timestamp"], utc=True)
                        df = df.sort_values("timestamp").reset_index(drop=True)
                    return df
            except Exception as exc:
                logger.warning("Hopsworks read failed for '%s' (%s); using local mirror.", name, exc)

        local_file = self._local_path(name)
        if local_file.exists():
            df = pd.read_parquet(local_file)
            if "timestamp" in df.columns:
                df["timestamp"] = pd.to_datetime(df["timestamp"], utc=True)
                df = df.sort_values("timestamp").reset_index(drop=True)
            return df
        return pd.DataFrame()

    def register_model(
        self,
        model_name: str,
        model_dir: Path,
        metrics: Dict[str, Any],
        description: str = "",
    ) -> None:
        """Register model artifacts + metrics in Hopsworks Model Registry (and local metadata)."""
        meta_path = MODELS_DIR / "registry_metadata.json"
        registry_meta: Dict[str, Any] = {}
        if meta_path.exists():
            try:
                registry_meta = json.loads(meta_path.read_text(encoding="utf-8"))
            except Exception:
                registry_meta = {}
        registry_meta[model_name] = {
            "metrics": metrics,
            "description": description,
            "local_dir": str(model_dir),
        }
        meta_path.write_text(json.dumps(registry_meta, indent=2, default=str), encoding="utf-8")

        if self._mr is not None:
            try:
                mr_model = self._mr.python.create_model(
                    name=model_name,
                    metrics={k: float(v) for k, v in metrics.items() if isinstance(v, (int, float))},
                    description=description,
                )
                mr_model.save(str(model_dir))
                logger.info("Registered model '%s' in Hopsworks Model Registry.", model_name)
            except Exception as exc:
                logger.warning("Hopsworks Model Registry save failed for '%s': %s", model_name, exc)
