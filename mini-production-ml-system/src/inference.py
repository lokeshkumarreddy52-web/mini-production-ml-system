"""Shared inference core used by BOTH the REST API and the batch CLI."""
import json
import logging
from pathlib import Path

import joblib
import numpy as np
import pandas as pd

from src.baselines import heuristic_score
from src.config import (ARTIFACT_DIR, CATEGORICAL, ID_COL, NUMERIC)
from src.data_pipeline import prepare_frame

log = logging.getLogger("churn.inference")


class ChurnPredictor:
    def __init__(self, artifact_dir: Path = ARTIFACT_DIR):
        self.loaded = False
        self.meta = {"model_version": "fallback-only", "threshold": 0.5,
                     "prior": 0.265, "numeric_bounds": {}, "categorical_levels": {},
                     "fallback_threshold": 0.5}
        try:
            self.pre = joblib.load(Path(artifact_dir) / "preprocessor.joblib")
            self.model = joblib.load(Path(artifact_dir) / "model.joblib")
            self.meta = json.loads((Path(artifact_dir) / "metadata.json").read_text())
            self.loaded = True
        except Exception as exc:  # artifacts missing/corrupt -> degraded mode
            log.error("Could not load artifacts (%s); running in fallback mode", exc)

    @property
    def version(self) -> str:
        return self.meta["model_version"]

    def unseen_categories(self, frame: pd.DataFrame) -> dict:
        out = {}
        for col, levels in self.meta["categorical_levels"].items():
            if col in frame:
                bad = set(frame[col].dropna().unique()) - set(levels)
                if bad:
                    out[col] = sorted(map(str, bad))
        return out

    def _clip(self, frame: pd.DataFrame) -> pd.DataFrame:
        for col, (lo, hi) in self.meta["numeric_bounds"].items():
            if col in frame:
                frame[col] = frame[col].clip(lo, hi)  # tame extreme outliers
        return frame

    def predict(self, raw: pd.DataFrame) -> pd.DataFrame:
        ids = raw[ID_COL].astype(str).to_numpy() if ID_COL in raw \
            else raw.index.astype(str).to_numpy()
        frame = prepare_frame(raw)
        proba, mode = None, "model"
        if self.loaded:
            try:
                frame = self._clip(frame)
                x = self.pre.transform(frame[NUMERIC + CATEGORICAL])
                proba = self.model.predict_proba(x)[:, 1]
            except Exception as exc:
                log.exception("Model scoring failed: %s", exc)
        thr = self.meta["threshold"]
        modes = np.full(len(raw), "model", dtype=object)
        if proba is None:
            proba, thr = heuristic_score(frame), self.meta["fallback_threshold"]
            modes[:] = "fallback_heuristic"
        else:  # row-level safety net for NaN/inf scores
            bad = ~np.isfinite(proba)
            if bad.any():
                proba[bad] = heuristic_score(frame)[bad]
                modes[bad] = "fallback_heuristic"
        return pd.DataFrame({
            ID_COL: ids,
            "churn_probability": np.round(proba, 6),
            "churn_prediction": (proba >= thr).astype(int),
            "mode": modes,
        })
