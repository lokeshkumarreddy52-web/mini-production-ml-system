"""Interpretable heuristic baseline, also reused as the serving fallback."""
import numpy as np
import pandas as pd


def heuristic_score(df: pd.DataFrame) -> np.ndarray:
    """Rule-of-thumb churn score from the three strongest known churn drivers:
    month-to-month contract, short tenure, fibre-optic internet.
    Needs no fitted state, so it can never fail because of a bad artifact."""
    m2m = (df.get("Contract") == "Month-to-month").to_numpy(dtype=float) \
        if "Contract" in df else np.zeros(len(df))
    tenure = pd.to_numeric(df.get("tenure"), errors="coerce") \
        if "tenure" in df else pd.Series(np.nan, index=df.index)
    short = (tenure < 12).fillna(False).to_numpy(dtype=float)
    fibre = (df.get("InternetService") == "Fiber optic").to_numpy(dtype=float) \
        if "InternetService" in df else np.zeros(len(df))
    return 0.10 + 0.30 * m2m + 0.25 * short + 0.10 * fibre
