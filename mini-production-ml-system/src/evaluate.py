"""Metric calculations and plots."""
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
from sklearn.metrics import (average_precision_score, confusion_matrix,
                             f1_score, precision_recall_curve,
                             precision_score, recall_score, roc_auc_score)

from src.config import COST_FN, COST_FP, MIN_PRECISION_TARGET


def recall_at_precision(y, p, min_precision=MIN_PRECISION_TARGET) -> float:
    prec, rec, _ = precision_recall_curve(y, p)
    ok = prec >= min_precision
    return float(rec[ok].max()) if ok.any() else 0.0


def expected_cost(y, pred, c_fn=COST_FN, c_fp=COST_FP) -> float:
    tn, fp, fn, tp = confusion_matrix(y, pred, labels=[0, 1]).ravel()
    return float(c_fn * fn + c_fp * fp)


def compute_metrics(y, p, threshold: float) -> dict:
    y = np.asarray(y)
    pred = (np.asarray(p) >= threshold).astype(int)
    tn, fp, fn, tp = confusion_matrix(y, pred, labels=[0, 1]).ravel()
    cost = expected_cost(y, pred)
    return {
        "pr_auc": float(average_precision_score(y, p)),
        "roc_auc": float(roc_auc_score(y, p)),
        "f1_macro": float(f1_score(y, pred, average="macro")),
        "precision": float(precision_score(y, pred, zero_division=0)),
        "recall": float(recall_score(y, pred)),
        f"recall_at_precision_{MIN_PRECISION_TARGET:.2f}": recall_at_precision(y, p),
        "cost_per_customer": cost / len(y),
        "threshold": float(threshold),
        "tn": int(tn), "fp": int(fp), "fn": int(fn), "tp": int(tp),
    }


def best_cost_threshold(y, p) -> float:
    """Threshold minimising expected business cost (FN costs COST_FN, FP COST_FP)."""
    grid = np.linspace(0.02, 0.98, 193)
    costs = [expected_cost(y, (p >= t).astype(int)) for t in grid]
    return float(grid[int(np.argmin(costs))])


def plot_pr_curves(y, scores: dict, path):
    fig, ax = plt.subplots(figsize=(5.5, 4.2))
    for name, p in scores.items():
        prec, rec, _ = precision_recall_curve(y, p)
        ax.plot(rec, prec, label=f"{name} (AP={average_precision_score(y, p):.3f})")
    ax.axhline(np.mean(y), ls="--", c="grey", lw=1, label="Prevalence")
    ax.set_xlabel("Recall"); ax.set_ylabel("Precision")
    ax.set_title("Precision-Recall curves (test set)")
    ax.legend(fontsize=8); fig.tight_layout(); fig.savefig(path, dpi=160); plt.close(fig)


def plot_confusion(y, p, threshold, path):
    cm = confusion_matrix(y, (p >= threshold).astype(int), labels=[0, 1])
    fig, ax = plt.subplots(figsize=(3.8, 3.4))
    ax.imshow(cm, cmap="Blues")
    for i in range(2):
        for j in range(2):
            ax.text(j, i, cm[i, j], ha="center", va="center",
                    color="white" if cm[i, j] > cm.max() / 2 else "black")
    ax.set_xticks([0, 1]); ax.set_yticks([0, 1])
    ax.set_xticklabels(["No churn", "Churn"]); ax.set_yticklabels(["No churn", "Churn"])
    ax.set_xlabel("Predicted"); ax.set_ylabel("Actual")
    ax.set_title(f"Confusion matrix @ thr={threshold:.2f}")
    fig.tight_layout(); fig.savefig(path, dpi=160); plt.close(fig)


def plot_importance(names, importances, path, top=12):
    idx = np.argsort(importances)[::-1][:top][::-1]
    fig, ax = plt.subplots(figsize=(5.5, 4))
    ax.barh([names[i] for i in idx], np.asarray(importances)[idx])
    ax.set_title("LightGBM feature importance (gain)")
    fig.tight_layout(); fig.savefig(path, dpi=160); plt.close(fig)
