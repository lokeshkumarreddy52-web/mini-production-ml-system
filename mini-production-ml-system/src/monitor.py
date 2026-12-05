"""Drift monitoring: PSI + KS on features and on the model score.

python -m src.monitor --current data/unseen_batch_sample.csv
python -m src.monitor --simulate        # injects synthetic drift for a demo
"""
import argparse
import json
import sys

import numpy as np
import pandas as pd
from scipy.stats import ks_2samp

from src.config import ARTIFACT_DIR, CATEGORICAL, REPORT_DIR
from src.inference import ChurnPredictor

PSI_WARN, PSI_ALERT = 0.10, 0.25
KS_P_ALERT = 0.01
EPS = 1e-4


def psi_numeric(ref, cur, bins=10) -> float:
    edges = np.unique(np.quantile(ref.dropna(), np.linspace(0, 1, bins + 1)))
    edges[0], edges[-1] = -np.inf, np.inf
    r = np.histogram(ref.dropna(), edges)[0] / max(ref.notna().sum(), 1)
    c = np.histogram(cur.dropna(), edges)[0] / max(cur.notna().sum(), 1)
    r, c = np.clip(r, EPS, None), np.clip(c, EPS, None)
    return float(np.sum((c - r) * np.log(c / r)))


def psi_categorical(ref, cur) -> float:
    cats = sorted(set(ref.dropna()) | set(cur.dropna()))
    r = ref.value_counts(normalize=True).reindex(cats).fillna(0).clip(lower=EPS)
    c = cur.value_counts(normalize=True).reindex(cats).fillna(0).clip(lower=EPS)
    return float(((c - r) * np.log(c / r)).sum())


def status(psi: float) -> str:
    return "ALERT" if psi >= PSI_ALERT else "WARN" if psi >= PSI_WARN else "ok"


def drift_report(ref: pd.DataFrame, cur: pd.DataFrame) -> pd.DataFrame:
    rows = []
    for col in [c for c in ref.columns if c in cur.columns]:
        if col in CATEGORICAL:
            psi, ks_p = psi_categorical(ref[col], cur[col]), np.nan
        else:
            r = pd.to_numeric(ref[col], errors="coerce"); c = pd.to_numeric(cur[col], errors="coerce")
            psi, ks_p = psi_numeric(r, c), float(ks_2samp(r.dropna(), c.dropna()).pvalue)
        rows.append({"feature": col, "psi": round(psi, 4),
                     "ks_pvalue": None if np.isnan(ks_p) else round(ks_p, 6),
                     "status": status(psi)})
    return pd.DataFrame(rows).sort_values("psi", ascending=False)


def simulate_drift(df: pd.DataFrame, seed=0) -> pd.DataFrame:
    rng = np.random.default_rng(seed)
    d = df.copy()
    d["tenure"] = (d["tenure"] * 0.5).round()                       # newer customer base
    d["MonthlyCharges"] = d["MonthlyCharges"] * 1.25                # price increase
    flip = rng.random(len(d)) < 0.35
    d.loc[flip, "Contract"] = "Month-to-month"                      # contract mix shift
    return d


def main(argv=None):
    ap = argparse.ArgumentParser()
    ap.add_argument("--current", help="CSV of recent production inputs")
    ap.add_argument("--simulate", action="store_true")
    ap.add_argument("--out", default=str(REPORT_DIR / "drift_report.json"))
    a = ap.parse_args(argv)
    ref = pd.read_csv(ARTIFACT_DIR / "reference_sample.csv")
    src = a.current or "data/unseen_batch_sample.csv"
    cur = pd.read_csv(src)
    if a.simulate:
        cur = simulate_drift(cur)
    pred = ChurnPredictor()
    cur = cur.copy(); cur["score"] = pred.predict(cur)["churn_probability"].to_numpy()
    rep = drift_report(ref, cur)
    n_alert = int((rep["status"] == "ALERT").sum())
    score_alert = rep.loc[rep.feature == "score", "status"].iloc[0] == "ALERT"
    retrain = score_alert or n_alert >= 3
    print(rep.to_string(index=False))
    print(f"\nALERT features: {n_alert} | score drift ALERT: {score_alert} | "
          f"RETRAIN TRIGGER: {retrain}")
    json.dump({"retrain_trigger": retrain, "n_alert_features": n_alert,
               "features": rep.to_dict("records")}, open(a.out, "w"), indent=2)
    sys.exit(2 if retrain else 0)


if __name__ == "__main__":
    main()
