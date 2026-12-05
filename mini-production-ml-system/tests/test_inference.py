import numpy as np
import pandas as pd

from src.config import CATEGORICAL, NUMERIC, TARGET
from src.data_pipeline import build_preprocessor, load_raw, load_splits, prepare_frame
from src.inference import ChurnPredictor

FEATS = NUMERIC + CATEGORICAL


def test_split_is_stratified_and_disjoint():
    tr, va, te = load_splits()
    assert not (set(tr.customerID) & set(va.customerID)) and not (set(tr.customerID) & set(te.customerID))
    rates = [d[TARGET].mean() for d in (tr, va, te)]
    assert max(rates) - min(rates) < 0.01


def test_preprocessor_fitted_on_train_only():
    """Scaler mean must equal TRAIN mean, not the full-data mean (no leakage)."""
    tr, va, te = load_splits()
    pre = build_preprocessor().fit(tr[FEATS])
    scaler = pre.named_transformers_["num"].named_steps["scale"]
    i = NUMERIC.index("tenure")
    assert np.isclose(scaler.mean_[i], tr["tenure"].mean())
    full = pd.concat([tr, va, te])["tenure"].mean()
    assert not np.isclose(scaler.mean_[i], full)


def test_batch_and_single_scoring_agree():
    p = ChurnPredictor(); df = pd.read_csv("data/unseen_batch_sample.csv").head(20)
    batch = p.predict(df)["churn_probability"].to_numpy()
    single = np.array([p.predict(df.iloc[[i]])["churn_probability"].iloc[0] for i in range(20)])
    assert np.allclose(batch, single, atol=1e-6)


def test_unseen_category_and_missing_values_do_not_crash():
    p = ChurnPredictor()
    df = pd.DataFrame([{"customerID": "a", "tenure": 3, "MonthlyCharges": 70, "Contract": "Weekly",
                        "PaymentMethod": "Crypto", "TotalCharges": None}])
    out = p.predict(df)
    assert out["mode"].iloc[0] == "model" and 0 <= out["churn_probability"].iloc[0] <= 1


def test_fallback_when_artifacts_missing(tmp_path):
    p = ChurnPredictor(tmp_path)
    df = pd.DataFrame([{"customerID": "a", "tenure": 3, "MonthlyCharges": 70, "Contract": "Month-to-month"}])
    out = p.predict(df)
    assert not p.loaded and out["mode"].iloc[0] == "fallback_heuristic"
    assert out["churn_prediction"].iloc[0] == 1
