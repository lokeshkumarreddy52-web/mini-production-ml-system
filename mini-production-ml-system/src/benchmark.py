"""Empirical profiling: API latency percentiles, batch throughput, robustness.

python -m src.benchmark            # starts uvicorn itself on port 8008
"""
import json
import subprocess
import sys
import time

import httpx
import numpy as np
import pandas as pd

from src.config import REPORT_DIR, ROOT
from src.inference import ChurnPredictor

PORT = 8008
BASE = f"http://127.0.0.1:{PORT}"
SAMPLE = {"customerID": "X-1", "tenure": 5, "MonthlyCharges": 80.5, "Contract": "Month-to-month",
          "TotalCharges": 402.5, "SeniorCitizen": 0, "gender": "Female", "Partner": "No",
          "Dependents": "No", "PhoneService": "Yes", "MultipleLines": "No",
          "InternetService": "Fiber optic", "OnlineSecurity": "No", "OnlineBackup": "No",
          "DeviceProtection": "No", "TechSupport": "No", "StreamingTV": "Yes",
          "StreamingMovies": "Yes", "PaperlessBilling": "Yes", "PaymentMethod": "Electronic check"}


def pct(a):
    a = np.asarray(a)
    return {"p50_ms": round(float(np.percentile(a, 50)), 2),
            "p95_ms": round(float(np.percentile(a, 95)), 2),
            "p99_ms": round(float(np.percentile(a, 99)), 2),
            "mean_ms": round(float(a.mean()), 2), "max_ms": round(float(a.max()), 2)}


def wait_ready(client):
    for _ in range(60):
        try:
            if client.get(f"{BASE}/health").status_code == 200:
                return
        except httpx.HTTPError:
            time.sleep(0.5)
    raise RuntimeError("server did not start")


def api_latency(client, n=2000, warmup=200):
    for _ in range(warmup):
        client.post(f"{BASE}/predict", json=SAMPLE)
    lat = []
    for _ in range(n):
        t = time.perf_counter(); r = client.post(f"{BASE}/predict", json=SAMPLE)
        lat.append((time.perf_counter() - t) * 1000); assert r.status_code == 200
    return {"requests": n, **pct(lat)}


def api_batch_latency(client, size=100, n=200):
    recs = [dict(SAMPLE, customerID=f"B-{i}") for i in range(size)]
    lat = []
    for _ in range(n):
        t = time.perf_counter(); r = client.post(f"{BASE}/predict_batch", json={"records": recs})
        lat.append((time.perf_counter() - t) * 1000); assert r.status_code == 200
    out = pct(lat); out["records_per_request"] = size
    out["records_per_sec"] = round(size / (np.mean(lat) / 1000), 1)
    return out


def batch_throughput():
    df = pd.read_csv(ROOT / "data" / "unseen_batch_sample.csv")
    big = pd.concat([df] * 36, ignore_index=True)  # ~50k rows
    p = ChurnPredictor()
    res = {}
    for n in (1409, 10_000, len(big)):
        part = big.iloc[:n]; ts = []
        for _ in range(5):
            t = time.perf_counter(); p.predict(part); ts.append(time.perf_counter() - t)
        res[f"{n}_rows"] = {"seconds_median": round(float(np.median(ts)), 4),
                            "records_per_sec": round(n / float(np.median(ts)), 0)}
    return res


def robustness(client):
    cases = {
        "valid_baseline": SAMPLE,
        "missing_optional_fields": {k: SAMPLE[k] for k in ("customerID", "tenure", "MonthlyCharges", "Contract")},
        "missing_required_field": {k: v for k, v in SAMPLE.items() if k != "tenure"},
        "unseen_category": dict(SAMPLE, PaymentMethod="Crypto wallet"),
        "extreme_monthly_charge_999": dict(SAMPLE, MonthlyCharges=999),
        "out_of_range_tenure_10000": dict(SAMPLE, tenure=10000),
        "negative_charge": dict(SAMPLE, MonthlyCharges=-5),
        "string_in_numeric_field": dict(SAMPLE, MonthlyCharges="abc"),
        "null_total_charges": dict(SAMPLE, TotalCharges=None),
        "unexpected_extra_field": dict(SAMPLE, foo="bar"),
        "empty_payload": {},
    }
    rows = []
    for name, body in cases.items():
        r = client.post(f"{BASE}/predict", json=body)
        j = r.json()
        rows.append({"case": name, "http_status": r.status_code,
                     "result": (f"p={j['churn_probability']:.3f} mode={j['mode']} warn={j['warnings']}"
                                if r.status_code == 200 else "rejected: " + str(j.get("detail", ""))[:60].replace("\n", " "))})
    return rows


def fallback_check():
    import os
    env = dict(os.environ, CHURN_ARTIFACT_DIR="/nonexistent")
    proc = subprocess.Popen([sys.executable, "-m", "uvicorn", "src.serving.app:app", "--port", str(PORT + 1),
                             "--log-level", "error"], cwd=ROOT, env=env)
    try:
        c = httpx.Client(timeout=10); b = f"http://127.0.0.1:{PORT + 1}"
        for _ in range(60):
            try:
                if c.get(f"{b}/health").status_code == 200: break
            except httpx.HTTPError: time.sleep(0.5)
        return {"health": c.get(f"{b}/health").json(), "predict": c.post(f"{b}/predict", json=SAMPLE).json()}
    finally:
        proc.terminate(); proc.wait()


def main():
    REPORT_DIR.mkdir(exist_ok=True)
    proc = subprocess.Popen([sys.executable, "-m", "uvicorn", "src.serving.app:app", "--port", str(PORT),
                             "--log-level", "error"], cwd=ROOT)
    try:
        client = httpx.Client(timeout=10); wait_ready(client)
        out = {"api_single_predict": api_latency(client),
               "api_batch_predict": api_batch_latency(client),
               "robustness": robustness(client)}
    finally:
        proc.terminate(); proc.wait()
    out["batch_cli_throughput"] = batch_throughput()
    out["fallback_mode"] = fallback_check()
    (REPORT_DIR / "benchmark.json").write_text(json.dumps(out, indent=2))
    print(json.dumps(out, indent=2))


if __name__ == "__main__":
    main()
