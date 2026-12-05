"""Central configuration: paths, schema, and business constants."""
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
DATA_PATH = ROOT / "data" / "telco_churn.csv"
ARTIFACT_DIR = ROOT / "artifacts"
REPORT_DIR = ROOT / "reports"

ID_COL = "customerID"
TARGET = "Churn"
SEED = 42

NUMERIC = ["SeniorCitizen", "tenure", "MonthlyCharges", "TotalCharges", "n_addons"]
CATEGORICAL = [
    "gender", "Partner", "Dependents", "PhoneService", "MultipleLines",
    "InternetService", "OnlineSecurity", "OnlineBackup", "DeviceProtection",
    "TechSupport", "StreamingTV", "StreamingMovies", "Contract",
    "PaperlessBilling", "PaymentMethod",
]
ADDON_COLS = ["OnlineSecurity", "OnlineBackup", "DeviceProtection",
              "TechSupport", "StreamingTV", "StreamingMovies"]
# Raw columns a client must supply (n_addons is derived inside the pipeline)
RAW_FEATURES = [c for c in NUMERIC if c != "n_addons"] + CATEGORICAL

# Business cost model: missing a churner (FN) costs more than a wasted
# retention offer (FP). Ratio is configurable and drives threshold tuning.
COST_FN = 5.0
COST_FP = 1.0
MIN_PRECISION_TARGET = 0.50  # for Recall@Precision
