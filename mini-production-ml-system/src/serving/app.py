"""FastAPI service.   uvicorn src.serving.app:app --port 8000"""
import logging
import os
import time
from collections import deque
from contextlib import asynccontextmanager
from pathlib import Path

import numpy as np
import pandas as pd
from fastapi import FastAPI, HTTPException

from src.config import ARTIFACT_DIR
from src.inference import ChurnPredictor
from src.serving.schemas import (BatchRequest, BatchResponse, CustomerFeatures,
                                 PredictionResponse)

logging.basicConfig(level=logging.INFO, format="%(asctime)s %(levelname)s %(name)s %(message)s")
log = logging.getLogger("churn.api")

STATE = {"predictor": None, "latencies_ms": deque(maxlen=10000),
         "requests": 0, "errors": 0, "fallbacks": 0}


@asynccontextmanager
async def lifespan(app: FastAPI):
    STATE["predictor"] = ChurnPredictor(Path(os.getenv("CHURN_ARTIFACT_DIR", ARTIFACT_DIR)))
    log.info("startup: model_loaded=%s version=%s",
             STATE["predictor"].loaded, STATE["predictor"].version)
    yield


app = FastAPI(title="Churn Scoring Service", version="1.0.0", lifespan=lifespan)


def _score(df: pd.DataFrame, extra_warn: bool = True):
    pred: ChurnPredictor = STATE["predictor"]
    out = pred.predict(df)
    unseen = pred.unseen_categories(df) if pred.loaded else {}
    return out, unseen


def _to_response(row, thr, version, warnings):
    return PredictionResponse(
        customerID=row["customerID"], churn_probability=float(row["churn_probability"]),
        churn_prediction=int(row["churn_prediction"]),
        threshold=thr if row["mode"] == "model" else STATE["predictor"].meta["fallback_threshold"],
        mode=row["mode"], model_version=version, warnings=warnings)


@app.get("/health")
def health():
    p: ChurnPredictor = STATE["predictor"]
    return {"status": "ok" if p.loaded else "degraded",
            "model_loaded": p.loaded, "model_version": p.version}


@app.get("/metrics")
def metrics():
    lat = np.array(STATE["latencies_ms"]) if STATE["latencies_ms"] else np.array([0.0])
    return {"requests": STATE["requests"], "errors": STATE["errors"],
            "fallback_responses": STATE["fallbacks"],
            "latency_ms": {"p50": float(np.percentile(lat, 50)),
                           "p95": float(np.percentile(lat, 95)),
                           "p99": float(np.percentile(lat, 99))}}


@app.post("/predict", response_model=PredictionResponse)
def predict(payload: CustomerFeatures):
    t0 = time.perf_counter()
    STATE["requests"] += 1
    try:
        df = pd.DataFrame([payload.model_dump()])
        out, unseen = _score(df)
        warns = [f"unseen category in {c}: {v}" for c, v in unseen.items()]
        row = out.iloc[0]
        if row["mode"] != "model":
            STATE["fallbacks"] += 1
            warns.append("served by heuristic fallback")
        resp = _to_response(row, STATE["predictor"].meta["threshold"],
                            STATE["predictor"].version, warns)
    except Exception as exc:
        STATE["errors"] += 1
        log.exception("predict failed")
        raise HTTPException(status_code=500, detail=f"scoring failed: {type(exc).__name__}")
    finally:
        STATE["latencies_ms"].append((time.perf_counter() - t0) * 1000)
    return resp


@app.post("/predict_batch", response_model=BatchResponse)
def predict_batch(payload: BatchRequest):
    t0 = time.perf_counter()
    STATE["requests"] += 1
    try:
        df = pd.DataFrame([r.model_dump() for r in payload.records])
        out, _ = _score(df)
        thr, ver = STATE["predictor"].meta["threshold"], STATE["predictor"].version
        STATE["fallbacks"] += int((out["mode"] != "model").sum())
        preds = [_to_response(r, thr, ver, []) for _, r in out.iterrows()]
    except Exception as exc:
        STATE["errors"] += 1
        log.exception("batch predict failed")
        raise HTTPException(status_code=500, detail=f"scoring failed: {type(exc).__name__}")
    finally:
        STATE["latencies_ms"].append((time.perf_counter() - t0) * 1000)
    return BatchResponse(model_version=ver, predictions=preds)
