"""Central configuration: paths, feature lists, split fractions, business costs."""
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
DATA_DIR = ROOT / "data"
RAW_CSV = DATA_DIR / "creditcard.csv"
ARTIFACT_DIR = ROOT / "artifacts"
REPORT_DIR = ROOT / "reports"

TARGET = "Class"
ID_COL = "transaction_id"
PCA_FEATURES = [f"V{i}" for i in range(1, 29)]
RAW_FEATURES = ["Time"] + PCA_FEATURES + ["Amount"]          # what the API receives
MODEL_FEATURES = PCA_FEATURES + ["log_amount", "hour_sin", "hour_cos"]  # what the model sees

# Temporal split: fractions of the time-ordered data
TRAIN_FRAC = 0.60
VAL_FRAC = 0.20          # test = remaining 0.20

# Business cost used for threshold selection (EUR, dataset currency)
FP_REVIEW_COST = 5.0     # analyst time to review a wrongly blocked transaction
FN_EXTRA_COST = 10.0     # chargeback handling on top of the lost amount

RANDOM_STATE = 42
MODEL_VERSION = "1.0.0"
