"""Architecture diagram -> reports/architecture.png"""
import matplotlib; matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.patches import FancyBboxPatch, FancyArrowPatch
fig, ax = plt.subplots(figsize=(10, 6.2)); ax.set_xlim(0, 100); ax.set_ylim(0, 62); ax.axis("off")
def box(x, y, w, h, t, c="#e8f0fe", ec="#3b5bdb", fs=8):
    ax.add_patch(FancyBboxPatch((x, y), w, h, boxstyle="round,pad=0.3,rounding_size=1.2", fc=c, ec=ec, lw=1.2))
    ax.text(x + w / 2, y + h / 2, t, ha="center", va="center", fontsize=fs)
def arr(x1, y1, x2, y2, ls="-"):
    ax.add_patch(FancyArrowPatch((x1, y1), (x2, y2), arrowstyle="-|>", mutation_scale=10, lw=1.1, color="#444", linestyle=ls))
ax.text(1, 60, "A. Offline training pipeline  (python -m src.train)", fontsize=9.5, weight="bold")
b = [(1, "Raw CSV\n7,043 rows"), (18, "Clean + feature\nengineering\n(stateless)"), (35, "Stratified split\n60 / 20 / 20"),
     (52, "Preprocessor.fit\n(TRAIN only)\nimpute/scale/OHE"), (69, "LightGBM\nscale_pos_weight\n25-trial search"), (86, "Threshold tuned\non VAL by\nbusiness cost")]
for x, t in b: box(x, 46, 13.5, 10, t)
for i in range(5): arr(b[i][0] + 13.7, 51, b[i + 1][0] - 0.2, 51)
box(44, 33, 38, 8, "artifacts/: model.joblib, preprocessor.joblib,\nmetadata.json (threshold, bounds, levels),\nreference_sample.csv", c="#fff4e6", ec="#e8590c", fs=7.5)
arr(75, 46, 70, 41.5); arr(92, 46, 80, 38)
ax.text(1, 29.5, "B. Serving layer  (one shared ChurnPredictor, two entry points)", fontsize=9.5, weight="bold")
box(1, 17, 15, 8, "Client / CRM\nJSON request", c="#f1f3f5", ec="#495057")
box(21, 17, 17, 8, "FastAPI\n/health /predict\n/predict_batch /metrics", c="#e6fcf5", ec="#0b7285")
box(21, 5, 17, 8, "Batch CLI\npredict_batch.py\n(chunked CSV)", c="#e6fcf5", ec="#0b7285")
box(43, 10, 15, 10, "Pydantic schema\nvalidation\n(422 on bad input)", c="#e6fcf5", ec="#0b7285")
box(63, 10, 17, 10, "ChurnPredictor\nclip outliers -> OHE\n(unseen=zeros) -> LGBM", c="#e6fcf5", ec="#0b7285")
box(85, 13, 14, 9, "Heuristic\nfallback\n(rule score)", c="#ffe3e3", ec="#c92a2a")
arr(16.2, 21, 20.8, 21); arr(38.2, 21, 42.8, 17); arr(38.2, 9, 42.8, 13); arr(58.2, 15, 62.8, 15)
arr(80.2, 17, 84.8, 17, ls="--"); ax.text(80.5, 23.6, "on failure", fontsize=7, color="#c92a2a")
arr(71.5, 9.8, 71.5, 7.2); box(54, 1, 34, 6, "Output: id, probability, label, mode, version, warnings", c="#f1f3f5", ec="#495057", fs=7.2)
arr(62, 33, 70, 20.3, ls=":")
box(1, 1.5, 19, 10, "C. Monitoring\n/metrics + logs ->\nmonitor.py (PSI / KS)\n-> alert / retrain", c="#f3f0ff", ec="#5f3dc4", fs=7.5)
plt.tight_layout(); plt.savefig("reports/architecture.png", dpi=170)
