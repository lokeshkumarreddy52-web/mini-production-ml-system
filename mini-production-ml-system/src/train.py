"""Train baselines + LightGBM, tune the decision threshold, serialise artifacts.

Run:  python -m src.train
"""
import json
import warnings
import logging
from datetime import datetime, timezone

import joblib
import lightgbm as lgb
import numpy as np
from sklearn.dummy import DummyClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import average_precision_score

from src.baselines import heuristic_score
from src.config import (ARTIFACT_DIR, CATEGORICAL, COST_FN, COST_FP, ID_COL,
                        NUMERIC, RAW_FEATURES, REPORT_DIR, SEED, TARGET)
from src.data_pipeline import build_preprocessor, load_splits
from src.evaluate import (best_cost_threshold, compute_metrics, plot_confusion,
                          plot_importance, plot_pr_curves)

logging.basicConfig(level=logging.INFO, format="%(asctime)s %(levelname)s %(message)s")
log = logging.getLogger("train")
warnings.filterwarnings("ignore", category=DeprecationWarning)
warnings.filterwarnings("ignore", message=".*eval_set.*")
FEATS = NUMERIC + CATEGORICAL


def sample_params(rng):
    return dict(
        num_leaves=int(rng.choice([8, 15, 31, 48])),
        learning_rate=float(rng.choice([0.02, 0.03, 0.05, 0.08])),
        min_child_samples=int(rng.choice([10, 20, 40, 60])),
        subsample=float(rng.choice([0.7, 0.85, 1.0])),
        colsample_bytree=float(rng.choice([0.6, 0.8, 1.0])),
        reg_lambda=float(rng.choice([0.0, 1.0, 5.0, 10.0])),
    )


def tune_lgbm(xtr, ytr, xva, yva, n_trials=25):
    rng = np.random.default_rng(SEED)
    spw = (ytr == 0).sum() / (ytr == 1).sum()  # class-weighted loss, no oversampling
    best = (-1, None, None)
    for t in range(n_trials):
        params = sample_params(rng)
        m = lgb.LGBMClassifier(n_estimators=800, scale_pos_weight=spw,
                               random_state=SEED, verbose=-1, **params)
        m.fit(xtr, ytr, eval_set=[(xva, yva)], eval_metric="average_precision",
              callbacks=[lgb.early_stopping(50, verbose=False)])
        ap = average_precision_score(yva, m.predict_proba(xva)[:, 1])
        log.info("trial %02d  val PR-AUC=%.4f  best_iter=%s  %s",
                 t, ap, m.best_iteration_, params)
        if ap > best[0]:
            best = (ap, m, params)
    return best


def main():
    ARTIFACT_DIR.mkdir(exist_ok=True); REPORT_DIR.mkdir(exist_ok=True)
    train, val, test = load_splits()
    log.info("split sizes train/val/test = %d/%d/%d | churn rate %.3f/%.3f/%.3f",
             len(train), len(val), len(test),
             train[TARGET].mean(), val[TARGET].mean(), test[TARGET].mean())
    ytr, yva, yte = (d[TARGET].to_numpy() for d in (train, val, test))

    # --- LEAKAGE GUARD: fit on train only, transform the rest ----------------
    pre = build_preprocessor().fit(train[FEATS])
    xtr, xva, xte = (pre.transform(d[FEATS]) for d in (train, val, test))
    names = list(pre.get_feature_names_out())

    scores = {"val": {}, "test": {}}
    # 1) Dummy prior
    dummy = DummyClassifier(strategy="prior").fit(xtr, ytr)
    scores["val"]["Dummy (prior)"] = dummy.predict_proba(xva)[:, 1]
    scores["test"]["Dummy (prior)"] = dummy.predict_proba(xte)[:, 1]
    # 2) Heuristic rule
    scores["val"]["Heuristic rule"] = heuristic_score(val)
    scores["test"]["Heuristic rule"] = heuristic_score(test)
    # 3) Class-weighted logistic regression
    lr = LogisticRegression(class_weight="balanced", max_iter=2000, C=0.5).fit(xtr, ytr)
    scores["val"]["Logistic Regression"] = lr.predict_proba(xva)[:, 1]
    scores["test"]["Logistic Regression"] = lr.predict_proba(xte)[:, 1]
    # 4) LightGBM (class-weighted, random search, early stopping on val PR-AUC)
    ap, gbm, params = tune_lgbm(xtr, ytr, xva, yva)
    log.info("best LightGBM val PR-AUC=%.4f params=%s", ap, params)
    scores["val"]["LightGBM"] = gbm.predict_proba(xva)[:, 1]
    scores["test"]["LightGBM"] = gbm.predict_proba(xte)[:, 1]

    # --- threshold tuned on VALIDATION (cost-weighted), reported on TEST ------
    results, thresholds = {}, {}
    for name in scores["val"]:
        thr = 0.5 if name == "Dummy (prior)" else best_cost_threshold(yva, scores["val"][name])
        thresholds[name] = thr
        results[name] = {"val": compute_metrics(yva, scores["val"][name], thr),
                         "test": compute_metrics(yte, scores["test"][name], thr)}
        t = results[name]["test"]
        log.info("%-20s TEST PR-AUC=%.3f F1m=%.3f P=%.3f R=%.3f cost/cust=%.3f thr=%.2f",
                 name, t["pr_auc"], t["f1_macro"], t["precision"], t["recall"],
                 t["cost_per_customer"], thr)

    # --- artifacts -------------------------------------------------------------
    joblib.dump(pre, ARTIFACT_DIR / "preprocessor.joblib", compress=3)
    joblib.dump(gbm, ARTIFACT_DIR / "model.joblib", compress=3)
    bounds = {c: [float(train[c].min()), float(train[c].max())] for c in NUMERIC}
    meta = {
        "model_version": datetime.now(timezone.utc).strftime("lgbm-%Y%m%d-%H%M"),
        "trained_at": datetime.now(timezone.utc).isoformat(),
        "threshold": thresholds["LightGBM"],
        "fallback_threshold": thresholds["Heuristic rule"],
        "prior": float(ytr.mean()),
        "cost_fn": COST_FN, "cost_fp": COST_FP,
        "best_params": params,
        "raw_features": RAW_FEATURES, "numeric": NUMERIC, "categorical": CATEGORICAL,
        "numeric_bounds": bounds,
        "categorical_levels": {c: sorted(train[c].dropna().unique().tolist()) for c in CATEGORICAL},
        "n_train": len(train),
    }
    (ARTIFACT_DIR / "metadata.json").write_text(json.dumps(meta, indent=2))
    # Drift reference = held-out VALIDATION rows + their model scores. Using train
    # scores would be optimistic (model is tighter on data it has seen) and cause
    # spurious score-drift alarms in production.
    ref = val[RAW_FEATURES].copy()
    ref["score"] = scores["val"]["LightGBM"]
    ref.to_csv(ARTIFACT_DIR / "reference_sample.csv", index=False)

    # --- reports ---------------------------------------------------------------
    (REPORT_DIR / "metrics.json").write_text(json.dumps(results, indent=2))
    plot_pr_curves(yte, {k: v for k, v in scores["test"].items() if k != "Dummy (prior)"},
                   REPORT_DIR / "pr_curves.png")
    plot_confusion(yte, scores["test"]["LightGBM"], thresholds["LightGBM"],
                   REPORT_DIR / "confusion_matrix.png")
    plot_importance(names, gbm.booster_.feature_importance("gain"), REPORT_DIR / "feature_importance.png")
    # export test split (unseen file for the batch CLI demo)
    test.drop(columns=[TARGET]).to_csv(ARTIFACT_DIR.parent / "data" / "unseen_batch_sample.csv", index=False)
    test[[ID_COL, TARGET]].to_csv(REPORT_DIR / "test_labels.csv", index=False)
    log.info("artifacts written to %s", ARTIFACT_DIR)


if __name__ == "__main__":
    main()
