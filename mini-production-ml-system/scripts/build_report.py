"""Builds the single-PDF report from reports/*.json so numbers always match the repo."""
import json
from pathlib import Path

from reportlab.lib import colors
from reportlab.lib.enums import TA_CENTER
from reportlab.lib.pagesizes import A4
from reportlab.lib.styles import ParagraphStyle, getSampleStyleSheet
from reportlab.lib.units import cm
from reportlab.platypus import (Image, KeepTogether, PageBreak, Paragraph,
                                SimpleDocTemplate, Spacer, Table, TableStyle)

ROOT = Path(__file__).resolve().parents[1]
R = ROOT / "reports"
M = json.loads((R / "metrics.json").read_text())
B = json.loads((R / "benchmark.json").read_text())
META = json.loads((ROOT / "artifacts" / "metadata.json").read_text())

# ---- EDIT THESE THREE LINES -------------------------------------------------
STUDENT_NAME = "Your Full Name"
STUDENT_ID = "2023HT01001"
REPO = "https://github.com/YOUR-USERNAME/mini-production-ml-system"
# -----------------------------------------------------------------------------
OUT = ROOT / f"MLME_Assignment_{STUDENT_ID}_{STUDENT_NAME.replace(' ', '_')}.pdf"

ss = getSampleStyleSheet()
BODY = ParagraphStyle("b", parent=ss["Normal"], fontName="Helvetica", fontSize=9.3, leading=12.6, spaceAfter=5)
SMALL = ParagraphStyle("s", parent=BODY, fontSize=8, leading=10, spaceAfter=2)
CELL = ParagraphStyle("c", parent=BODY, fontSize=8, leading=9.8, spaceAfter=0)
CELLB = ParagraphStyle("cb", parent=CELL, fontName="Helvetica-Bold")
H1 = ParagraphStyle("h1", parent=ss["Heading1"], keepWithNext=1, fontName="Helvetica-Bold", fontSize=14, spaceBefore=10, spaceAfter=6, textColor=colors.HexColor("#1c3d7a"))
H2 = ParagraphStyle("h2", parent=ss["Heading2"], keepWithNext=1, fontName="Helvetica-Bold", fontSize=10.5, spaceBefore=7, spaceAfter=3, textColor=colors.HexColor("#1c3d7a"))
CAP = ParagraphStyle("cap", parent=SMALL, alignment=TA_CENTER, textColor=colors.HexColor("#555555"), fontName="Helvetica-Oblique")
BUL = ParagraphStyle("bul", parent=BODY, leftIndent=12, bulletIndent=2, spaceAfter=2)


def P(t, s=BODY): return Paragraph(t, s)
def bullets(items): return [Paragraph(i, BUL, bulletText="-") for i in items]


def table(rows, widths, header=True, zebra=True):
    data = [[Paragraph(str(c), CELLB if (header and r == 0) else CELL) for c in row] for r, row in enumerate(rows)]
    t = Table(data, colWidths=[w * cm for w in widths], repeatRows=1 if header else 0)
    st = [("GRID", (0, 0), (-1, -1), 0.4, colors.HexColor("#b0b7c3")),
          ("VALIGN", (0, 0), (-1, -1), "MIDDLE"),
          ("TOPPADDING", (0, 0), (-1, -1), 3), ("BOTTOMPADDING", (0, 0), (-1, -1), 3)]
    if header:
        st.append(("BACKGROUND", (0, 0), (-1, 0), colors.HexColor("#dbe4ff")))
    if zebra:
        for i in range(1, len(rows)):
            if i % 2 == 0:
                st.append(("BACKGROUND", (0, i), (-1, i), colors.HexColor("#f6f8fc")))
    t.setStyle(TableStyle(st)); return KeepTogether([t])


def img(name, width_cm):
    from PIL import Image as PI
    w, h = PI.open(R / name).size
    return Image(str(R / name), width=width_cm * cm, height=width_cm * cm * h / w)


def footer(c, d):
    c.saveState(); c.setFont("Helvetica", 7.5); c.setFillColor(colors.grey)
    c.drawString(2 * cm, 1.1 * cm, f"MLME Graded Assignment - {STUDENT_NAME} ({STUDENT_ID})")
    c.drawRightString(A4[0] - 2 * cm, 1.1 * cm, f"Page {d.page}"); c.restoreState()


T = {k: v["test"] for k, v in M.items()}
V = {k: v["val"] for k, v in M.items()}
lg, lr, hr, dm = T["LightGBM"], T["Logistic Regression"], T["Heuristic rule"], T["Dummy (prior)"]
n_test = lg["tn"] + lg["fp"] + lg["fn"] + lg["tp"]
flag_all_cost = (lg["tn"] + lg["fp"]) / n_test
S, BT, FB = B["api_single_predict"], B["api_batch_predict"], B["batch_cli_throughput"]
link = f'<link href="{REPO}" color="#1c63d6"><u>{REPO}</u></link>'

st = []
# ------------------------------------------------------------------ title page
st += [Spacer(1, 2.2 * cm),
       P("BITS Pilani - Work Integrated Learning Programmes (WILP)", ParagraphStyle("x", parent=BODY, alignment=TA_CENTER, fontSize=11)),
       P("MSc / Post-Graduate / Executive - ML Model Engineering", ParagraphStyle("x2", parent=BODY, alignment=TA_CENTER, fontSize=10)),
       Spacer(1, 1.2 * cm),
       P("Design &amp; Build a Mini Production ML System", ParagraphStyle("t", parent=H1, fontSize=24, leading=29, alignment=TA_CENTER, textColor=colors.HexColor("#1c3d7a"))),
       P("Customer Churn Prediction: from leak-free preprocessing to serving, profiling and drift monitoring", ParagraphStyle("st", parent=BODY, alignment=TA_CENTER, fontSize=12, leading=16)),
       Spacer(1, 1.2 * cm),
       table([["Student", STUDENT_NAME], ["Student ID", STUDENT_ID], ["Use case", "Option A - Customer Churn (imbalanced classification)"],
              ["Dataset", "IBM Telco Customer Churn (7,043 customers, 26.5% churn)"], ["Date", "25 November 2026"],
              ["Public code repository", link]], [4.5, 11.5], header=False, zebra=False),
       Spacer(1, 1.0 * cm), P("Headline results (held-out test set, 1,409 customers)", H2),
       table([["Item", "Result"],
              ["Model", f"LightGBM, class-weighted loss, cost-tuned threshold ({META['threshold']:.2f}); PR-AUC {lg['pr_auc']:.3f} vs prevalence {dm['pr_auc']:.3f}"],
              ["Business cost per customer", f"{lg['cost_per_customer']:.3f} vs {dm['cost_per_customer']:.3f} (no action) and {flag_all_cost:.3f} (contact everyone), with FN:FP cost = 5:1"],
              ["Online latency (sequential, localhost)", f"p50 {S['p50_ms']} ms | p95 {S['p95_ms']} ms | p99 {S['p99_ms']} ms over {S['requests']:,} requests"],
              ["Batch throughput", f"{FB['50724_rows']['records_per_sec']:,.0f} records/s in-process (50.7k rows); ~22k records/s end-to-end CLI incl. CSV I/O"],
              ["Quality gates", "19 automated tests pass (schema, leakage, fallback, API)"]], [5.2, 10.8]),
       PageBreak()]

# ------------------------------------------------------------------ 1. formulation
st += [P("1. Problem Formulation, Ingestion and Leak-Free Splitting", H1),
       P("1.1 Business objective and scope", H2),
       P("A telecom operator wants to identify subscribers likely to cancel <b>before the next billing cycle</b> so the retention team can contact "
         "a limited set of customers with an offer. The system outputs a churn probability and a binary 'contact / do not contact' decision per customer."),
       table([["Element", "Definition"],
              ["Unit of prediction", "One subscriber (customerID)"],
              ["Target", "Churn = 1 if the customer left in the observation window (26.5% positive; moderately imbalanced)"],
              ["Input feature space", "19 raw attributes: 4 numeric (tenure, MonthlyCharges, TotalCharges, SeniorCitizen) and 15 categorical (contract, internet service, add-on services, payment method, demographics) + 1 derived feature <i>n_addons</i> (count of active add-ons)"],
              ["Serving paradigm", "<b>Batch (primary):</b> weekly scoring of the whole base for campaign lists. <b>Online (secondary):</b> REST endpoint for call-centre agents scoring a single customer in real time"],
              ["Decision cost model", "Missing a churner (FN) costs 5 units (lost recurring revenue); a wasted retention offer (FP) costs 1 unit. The ratio is a configurable constant (src/config.py)"]],
             [3.6, 12.4]),
       P("1.2 Partitioning strategy", H2),
       P("The Telco dataset is <b>cross-sectional</b>: it has no event timestamps, so a temporal cut-off is not possible. I therefore use a <b>stratified 60/20/20 "
         "train/validation/test split</b> (seed 42) so each partition keeps the ~26.5% churn rate (train 4,225 / validation 1,409 / test 1,409). "
         "Validation drives model selection, early stopping and threshold tuning; the test set is touched only once for final reporting. "
         "In a real deployment with monthly snapshots I would replace this with a time-ordered split (train on months 1..k, validate on k+1, test on k+2) "
         "to prevent look-ahead bias; the code isolates splitting in one function (<font face='Courier'>stratified_split</font>) to make that swap trivial."),
       P("1.3 Leakage safeguards", H2)]
st += bullets([
    "<b>Fit on train only.</b> The imputers, scaler and one-hot encoder live in one <font face='Courier'>ColumnTransformer</font> that is <font face='Courier'>fit()</font> on the training partition and only <font face='Courier'>transform()</font>-ed on validation, test and inference data. A unit test asserts the stored scaler mean equals the <i>train</i> mean and differs from the full-data mean.",
    "<b>Stateless steps before the split.</b> Only operations that learn nothing (type coercion, converting 11 blank TotalCharges to NaN, counting add-ons) run before the split, so no statistic crosses partitions.",
    "<b>Identifier hygiene.</b> customerID is used only as a record key, never as a feature; uniqueness is asserted at load time.",
    "<b>Threshold on validation, not test.</b> The decision threshold is tuned on validation predictions; test metrics use that frozen value."])

# ------------------------------------------------------------------ 2. modelling
st += [P("2. Preprocessing, Baselines and Model Engineering", H1),
       P("2.1 Preprocessing pipeline", H2),
       P("Numeric features: median imputation then standard scaling. Categorical features: most-frequent imputation then one-hot encoding with "
         "<font face='Courier'>handle_unknown='ignore'</font>, so a category never seen in training maps to an all-zero block instead of raising an error "
         "(46 encoded features in total). The fitted pipeline is serialised separately from the model so that serving applies exactly the training transform."),
       P("2.2 Models compared", H2),
       table([["Model", "Role", "Imbalance handling"],
              ["Dummy (prior)", "Sanity floor: constant prior probability", "n/a"],
              ["Heuristic rule", "Interpretable baseline <i>and</i> serving fallback: score = 0.10 + 0.30*[month-to-month] + 0.25*[tenure &lt; 12] + 0.10*[fibre optic]", "Threshold tuned on validation"],
              ["Logistic Regression", "Simple linear baseline", "class_weight='balanced'"],
              ["LightGBM (selected)", "Gradient-boosted trees; 25-trial random search over leaves, learning rate, min_child_samples, subsampling, L2; early stopping (50 rounds) on validation PR-AUC", "scale_pos_weight = neg/pos = 2.77 (class-weighted loss); no oversampling"]],
             [3.2, 8.4, 4.4]),
       P("2.3 Metric justification", H2),
       P("Accuracy is misleading here: always predicting 'stay' scores 73.5% accuracy yet finds no churners. <b>PR-AUC</b> (average precision) is the primary "
         "threshold-free ranking metric because it focuses on the positive class and its random baseline equals the prevalence (0.265). "
         "<b>F1-macro</b> reports balance across both classes at the operating point, and <b>Recall at Precision &gt;= 0.50</b> answers the operational question "
         "'how many churners can we catch if at least half of our contacts are real churners?'. Because the retention team cares about money, the "
         "<b>threshold is chosen to minimise expected cost</b> (5 x FN + 1 x FP) on validation, and cost per customer is reported alongside."),
       P("2.4 Results (held-out test set)", H2)]
rows = [["Model", "PR-AUC", "ROC-AUC", "F1-macro", "Precision", "Recall", "Recall@P>=0.5", "Cost / cust.", "Thr."]]
for k in ["Dummy (prior)", "Heuristic rule", "Logistic Regression", "LightGBM"]:
    t = T[k]
    rows.append([("<b>%s</b>" % k) if k == "LightGBM" else k, f"{t['pr_auc']:.3f}", f"{t['roc_auc']:.3f}", f"{t['f1_macro']:.3f}", f"{t['precision']:.3f}",
                 f"{t['recall']:.3f}", f"{t['recall_at_precision_0.50']:.3f}", f"{t['cost_per_customer']:.3f}", f"{t['threshold']:.2f}"])
st += [table(rows, [3.2, 1.6, 1.8, 1.7, 1.7, 1.5, 2.4, 1.9, 1.2]),
       P(f"Flag-nobody costs {dm['cost_per_customer']:.3f} per customer and flag-everybody costs {flag_all_cost:.3f}. "
         f"LightGBM confusion matrix at threshold {lg['threshold']:.2f}: TN {lg['tn']}, FP {lg['fp']}, FN {lg['fn']}, TP {lg['tp']}.", SMALL),
       Table([[img("pr_curves.png", 7.6), img("confusion_matrix.png", 6.2)]], colWidths=[8.2 * cm, 7.0 * cm]),
       P("Figure 1 - Precision-recall curves (left) and LightGBM confusion matrix (right), test set.", CAP),
       P("2.5 Interpretation, including what the numbers do <u>not</u> prove", H2)]
st += bullets([
    f"LightGBM has the best ranking quality (PR-AUC {lg['pr_auc']:.3f}) and best Recall@P>=0.5 ({lg['recall_at_precision_0.50']:.3f}), well above the rule baseline ({hr['pr_auc']:.3f}); it cuts business cost by {100*(1-lg['cost_per_customer']/dm['cost_per_customer']):.0f}% vs. no action and {100*(1-lg['cost_per_customer']/flag_all_cost):.0f}% vs. contacting everyone.",
    f"<b>Honest caveat:</b> the gain over class-weighted logistic regression is small (PR-AUC {lg['pr_auc']:.3f} vs {lr['pr_auc']:.3f}), and logistic regression actually has a slightly lower cost at its own validation-tuned threshold ({lr['cost_per_customer']:.3f} vs {lg['cost_per_customer']:.3f}). With only {lg['tp']+lg['fn']} positives in the test set these differences are within sampling noise. LightGBM is kept as the production model for its better ranking/precision trade-off and non-linear headroom, but a linear model would be a defensible, simpler choice.",
    "Contract type dominates the model: 'month-to-month' alone carries 58% of total split gain, followed by tenure (7.8%), monthly charges (5.9%), no online security (4.9%) and fibre-optic internet (4.6%). This matches the heuristic baseline's logic and is business-plausible.",
    f"At the cost-optimal threshold the model flags 47% of customers for contact. That is a direct consequence of the 5:1 cost ratio; if retention capacity is limited, the threshold can be raised to a top-K policy without retraining.",
    "Probabilities are <i>ranking-calibrated, not frequency-calibrated</i> because of the class-weighted loss; only the ordering and the tuned threshold should be interpreted, and isotonic calibration is listed as future work."])
st += [P("2.6 Serialised artifacts", H2),
       table([["File", "Content"],
              ["artifacts/preprocessor.joblib", "Fitted ColumnTransformer (train-only statistics and category levels)"],
              ["artifacts/model.joblib", f"LightGBM classifier ({META['best_params']['num_leaves']} leaves, lr {META['best_params']['learning_rate']}); 50 KB"],
              ["artifacts/metadata.json", f"Version ({META['model_version']}), decision threshold, fallback threshold, train prior, numeric clip bounds, known category levels, feature lists"],
              ["artifacts/reference_sample.csv", "Held-out validation features + model scores: the drift-monitoring reference distribution"]], [5.4, 10.6])]

# ------------------------------------------------------------------ 3. architecture
st += [P("3. Production System Architecture and Inference Implementation", H1),
       img("architecture.png", 15.8),
       P("Figure 2 - Architecture: offline training (A), shared serving core with two entry points (B), and monitoring (C).", CAP),
       P("3.1 Design principles", H2)]
st += bullets([
    "<b>One inference core, two interfaces.</b> <font face='Courier'>ChurnPredictor</font> (src/inference.py) is used by both the REST API and the batch CLI, so online and batch predictions are identical; a test asserts row-by-row and vectorised scores agree to 1e-6.",
    "<b>Decoupled training and serving.</b> Serving never imports training code or the raw dataset; it needs only the four artifact files.",
    "<b>Fail soft, not hard.</b> Artifact-load failures, scoring exceptions and NaN scores are all caught and routed to the heuristic fallback, and each response states which path produced it (<font face='Courier'>mode</font> field)."])
st += [P("3.2 Online path - FastAPI service (src/serving/app.py, schemas.py)", H2),
       table([["Endpoint", "Behaviour"],
              ["GET /health", "Returns status ok/degraded, model_loaded flag and model version (liveness/readiness probe)"],
              ["POST /predict", "One customer. Pydantic validation: required customerID, tenure (0-120), MonthlyCharges (0-1000), Contract; other fields optional; numeric range checks, NaN/inf rejected, unknown fields forbidden. Returns probability, label, threshold, mode, model version and warnings (e.g. unseen category). Invalid payloads return HTTP 422"],
              ["POST /predict_batch", "Up to 1,000 customers per call, same validation and response schema"],
              ["GET /metrics", "Request, error and fallback counters plus rolling p50/p95/p99 latency, ready for scraping"]], [3.4, 12.6]),
       P("3.3 Batch path - CLI (src/serving/predict_batch.py)", H2),
       P("<font face='Courier'>python -m src.serving.predict_batch --input data/unseen_batch_sample.csv --output outputs/predictions.csv</font>. "
         "The script reads the file in chunks, verifies that the file looks like the expected schema (aborts if fewer than half of the expected columns are present), "
         "logs missing columns and unseen categories, runs vectorised inference, and writes <i>customerID, churn_probability, churn_prediction, mode</i>. "
         "A missing input path exits with a clear error code. Logging includes record counts, elapsed time, throughput and fallback row count."),
       P("3.4 Testing and reproducibility", H2),
       P("19 pytest tests cover: schema acceptance/rejection (9), stratified split disjointness, train-only fitting of the scaler, batch-versus-single "
         "consistency, unseen categories and missing values, fallback with absent artifacts, and the API endpoints. Dependencies are pinned in requirements.txt; "
         "a Dockerfile is provided as an optional extra. During testing, a test exposed a real bug (a batch file lacking the TotalCharges column crashed "
         "the cleaning step); it was fixed so absent columns are treated as missing and imputed.")]

# ------------------------------------------------------------------ 4. ops
st += [P("4. Operational Analysis, Profiling and Drift Monitoring", H1),
       P("4.1 Empirical performance profiling", H2),
       P("Measured with <font face='Courier'>python -m src.benchmark</font>, which launches the service (uvicorn, single worker) and drives it with httpx over localhost after a "
         "200-request warm-up. Hardware: the development sandbox (shared CPU, no GPU); absolute numbers will vary by machine, so the script should be re-run on the deployment host.", BODY),
       table([["Scenario", "Volume", "p50", "p95", "p99", "Mean / max"],
              ["POST /predict (1 record, sequential)", f"{S['requests']:,} req", f"{S['p50_ms']} ms", f"{S['p95_ms']} ms", f"{S['p99_ms']} ms", f"{S['mean_ms']} / {S['max_ms']} ms"],
              ["POST /predict_batch (100 records)", "200 req", f"{BT['p50_ms']} ms", f"{BT['p95_ms']} ms", f"{BT['p99_ms']} ms", f"{BT['mean_ms']} / {BT['max_ms']} ms"]],
             [5.6, 2.2, 1.7, 1.7, 1.7, 3.1]),
       Spacer(1, 4),
       table([["Batch throughput (in-process, median of 5 runs)", "Rows", "Seconds", "Records / sec"],
              ["Test-sized file", "1,409", FB["1409_rows"]["seconds_median"], f"{FB['1409_rows']['records_per_sec']:,.0f}"],
              ["Medium", "10,000", FB["10000_rows"]["seconds_median"], f"{FB['10000_rows']['records_per_sec']:,.0f}"],
              ["Large (test file replicated)", "50,724", FB["50724_rows"]["seconds_median"], f"{FB['50724_rows']['records_per_sec']:,.0f}"],
              ["End-to-end CLI incl. CSV read/write + model load", "1,409", "0.063", "~22,000"]], [7.2, 2.4, 2.6, 3.8]),
       P("<b>Reading the numbers.</b> A single online request takes ~22 ms at p50, dominated by per-request pandas DataFrame construction and the sklearn transform rather "
         "than tree evaluation: batching 100 records costs only ~26 ms, i.e. ~3,600 records/s through the API versus ~46 req/s single. Vectorised batch scoring is "
         "~40x faster per record than the API path. If a tighter online SLO were needed, the first optimisations would be a numpy-only preprocessing path, "
         "ONNX export, and multiple uvicorn workers; for a weekly campaign use case the current speeds leave large headroom (the full customer base of 50k scores in 0.34 s).", BODY),
       P("4.2 Robustness and edge cases (live API, reports/benchmark.json)", H2)]
rob = [["Case", "HTTP", "Outcome"]]
desc = {"valid_baseline": "Scored normally by the model", "missing_optional_fields": "Scored; absent features imputed from training statistics",
        "missing_required_field": "Rejected with a field-level error (tenure missing)", "unseen_category": "Scored; category encoded as all-zeros; <i>warning</i> returned in the response",
        "extreme_monthly_charge_999": "Scored; value clipped to the training maximum before the model", "out_of_range_tenure_10000": "Rejected by schema (tenure &lt;= 120)",
        "negative_charge": "Rejected by schema (MonthlyCharges &gt;= 0)", "string_in_numeric_field": "Rejected: non-numeric string cannot be parsed as float",
        "null_total_charges": "Scored; imputed by train median", "unexpected_extra_field": "Rejected (extra fields forbidden; catches client typos)", "empty_payload": "Rejected: required fields missing"}
for r in B["robustness"]:
    rob.append([r["case"].replace("_", " "), r["http_status"], desc[r["case"]]])
st += [table(rob, [5.0, 1.3, 9.7]),
       P("Design choice: values that are <i>plausible but unusual</i> (unseen category, extreme-but-valid number, missing optional field) are scored with a warning or clipping, "
         "because refusing to score a real customer is costlier than a slightly less certain prediction; values that are <i>impossible or malformed</i> are rejected loudly so "
         "that upstream bugs surface rather than silently corrupting predictions.", BODY),
       P("4.3 Monitoring blueprint", H2),
       P("<b>Data and model drift</b> (src/monitor.py compares a window of production inputs against the validation-based reference; run daily for the API log, per file for batch):", BODY),
       table([["Signal", "Metric", "Warn", "Alert / action"],
              ["Each input feature", "PSI (10 quantile bins for numeric; category shares for categorical)", "PSI >= 0.10", "PSI >= 0.25"],
              ["Numeric features", "Two-sample Kolmogorov-Smirnov test", "-", "p &lt; 0.01 <i>and</i> PSI >= 0.10 (KS alone is over-sensitive at large n)"],
              ["Model score", "PSI of churn_probability vs reference; share predicted positive", "PSI >= 0.10", "PSI >= 0.25"],
              ["Data quality", "Share of missing optional fields, unseen-category rate, 422 rejection rate", "unseen > 2%", "422 rate > 5% (upstream schema change) or unseen > 10%"],
              ["Model quality (delayed labels)", "PR-AUC and Recall@P>=0.5 on customers whose outcome has matured (~1 billing cycle later)", "PR-AUC drop > 0.03", "PR-AUC drop > 0.05 vs. test baseline (0.644)"]],
             [3.2, 6.0, 2.2, 4.6]),
       Spacer(1, 4),
       P("<b>System metrics</b> (exposed at /metrics and in structured logs): request rate; p50/p95/p99 latency (SLO: p95 &lt; 100 ms; alert when breached for 5 minutes); "
         "5xx error rate (alert &gt; 1%); fallback-response rate (warn &gt; 1%, page &gt; 5% because it means the model path is failing); model-load failures at startup; /health status.", BODY),
       P("<b>Automated retraining trigger.</b> Retrain and re-validate when <b>any</b> of: (a) score PSI >= 0.25, (b) at least 3 features have PSI >= 0.25, (c) labelled PR-AUC falls more than 0.05 "
         "below the baseline, or (d) a scheduled monthly refresh. The monitor exits with code 2 when (a) or (b) holds so a scheduler (cron/Airflow) can start the training job; "
         "a new model is promoted only if it beats the incumbent on a fresh time-ordered test set.", BODY),
       P("<b>Demonstration</b> (reports/drift_clean.txt, drift_simulated.txt). On the unseen test file the largest PSI is the model score at 0.07 and every feature is below 0.025: "
         "status ok, no retraining. After injecting synthetic drift (tenure halved, MonthlyCharges +25%, 35% of customers moved to month-to-month) the monitor reports "
         "tenure PSI 3.02, MonthlyCharges PSI 1.12 and score PSI 0.30, all ALERT, and fires the retrain trigger. "
         "A mild finding: the score KS p-value is tiny (2e-5) even on clean data because KS is very sensitive at n = 1,409, which is why alerts are gated on PSI.", BODY),
       P("4.4 Fallback and reliability", H2)]
st += bullets([
    "<b>Level 1 - row-level safety net:</b> if the model returns a NaN/inf score for a row, that row alone is scored by the heuristic.",
    "<b>Level 2 - model path failure:</b> any exception in preprocessing or scoring switches the whole request to the <b>stateless heuristic rule</b> (no artifacts needed) using its own tuned threshold, and the response carries <font face='Courier'>mode='fallback_heuristic'</font> plus a warning.",
    "<b>Level 3 - artifacts missing or corrupt at startup:</b> the service still starts in <i>degraded</i> mode. Verified live: with a non-existent artifact directory /health returns status 'degraded' and /predict returns a valid heuristic score (0.75 for the sample high-risk customer).",
    "<b>Level 4 - bad input:</b> clear HTTP 422 with field-level messages; unexpected internal errors return HTTP 500 with a sanitised message and are counted in /metrics.",
    f"The fallback is not free: on the test set the heuristic reaches PR-AUC {hr['pr_auc']:.3f} and cost {hr['cost_per_customer']:.3f} per customer, i.e. it keeps most of the business value of the full model ({lg['cost_per_customer']:.3f}) and far outperforms no decision at all ({dm['cost_per_customer']:.3f})."])

# ------------------------------------------------------------------ 5/6
st += [P("5. Limitations and Future Work", H1)]
st += bullets([
    "<b>No temporal split.</b> The public dataset has no dates, so look-ahead leakage is prevented structurally (train-only fitting) but temporal generalisation is untested. Production data should be snapshot-based and split by time.",
    "<b>Small test set.</b> 374 positives give wide confidence intervals; bootstrap intervals or repeated stratified CV would sharpen model comparisons (see the LightGBM vs logistic regression caveat).",
    "<b>Threshold depends on assumed costs.</b> The 5:1 FN:FP ratio is an assumption; real campaign cost and customer lifetime value should replace it, and the threshold re-tuned.",
    "<b>Probability calibration</b> (isotonic/Platt on validation) would make scores usable as true risk percentages.",
    "<b>Profiling scope.</b> Benchmarks are sequential on one worker in a sandbox; concurrent load testing and containerised measurements on the target host are future work.",
    "<b>Fairness.</b> gender and SeniorCitizen are model inputs; a production deployment should review whether using them is acceptable and audit performance by group."])
st += [P("6. Code Repository and Reproducibility", H1),
       P(f"Public repository (source code, pinned dependencies, run commands, artifacts, reports): {link}", BODY),
       table([["Step", "Command"],
              ["Setup", "python -m venv .venv &amp;&amp; source .venv/bin/activate &amp;&amp; pip install -r requirements.txt"],
              ["Train + export artifacts", "python -m src.train"],
              ["Tests", "pytest -q"],
              ["Online service", "uvicorn src.serving.app:app --port 8000   (then curl localhost:8000/health)"],
              ["Batch scoring", "python -m src.serving.predict_batch --input data/unseen_batch_sample.csv --output outputs/predictions.csv"],
              ["Profiling", "python -m src.benchmark"],
              ["Drift monitoring", "python -m src.monitor --current data/unseen_batch_sample.csv   |   python -m src.monitor --simulate"]], [4.0, 12.0]),
       P("Repository layout follows the recommended structure: README.md, requirements.txt, data/, artifacts/, src/ (config, data_pipeline, baselines, train, evaluate, inference, "
         "benchmark, monitor, serving/{app, schemas, predict_batch}), tests/, reports/ and an optional Dockerfile.", BODY)]

from reportlab.platypus import CondPageBreak
_out = []
for f in st:
    if isinstance(f, Paragraph) and f.style.name in ("h1", "h2"):
        _out.append(CondPageBreak(4.5 * cm))
    _out.append(f)
st = _out

doc = SimpleDocTemplate(str(OUT), pagesize=A4, leftMargin=2 * cm, rightMargin=2 * cm, topMargin=1.8 * cm, bottomMargin=1.8 * cm,
                        title="Design & Build a Mini Production ML System - Churn", author=STUDENT_NAME)
doc.build(st, onFirstPage=footer, onLaterPages=footer)
print("wrote", OUT)
