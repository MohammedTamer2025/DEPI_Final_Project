"""Paths and constants. Nothing else in the project hard-codes a path."""
from pathlib import Path

# src/config.py -> src -> scripts_folder -> project root (where data/, models/, reports/ live)
BASE_DIR = Path(__file__).resolve().parents[2]
RAW_DIR = BASE_DIR / "data" / "raw"
CLEAN_DIR = BASE_DIR / "data" / "cleaned"
DEMO_DIR = BASE_DIR / "data" / "demo"
MODELS_DIR = BASE_DIR / "models"
REPORTS_DIR = BASE_DIR / "reports"
FIGURES_DIR = REPORTS_DIR / "figures"

ID_COL = "TransactionID"
TIME_COL = "TransactionDT"
TARGET = "isFraud"
AMOUNT_COL = "TransactionAmt"
MISSING = "__missing__"

RANDOM_STATE = 42
N_JOBS = 8
PRECISION_TARGET = 0.80
TOP_K_FRACTION = 0.01

# Artifact file names (all inside MODELS_DIR)
PREPROCESSOR_FILE = "preprocessor.joblib"
FEATURE_COLUMNS_FILE = "feature_columns.json"
MEDIANS_FILE = "train_medians.npy"
TEMPLATE_FILE = "input_template.csv"
MODEL_FILE = "tuned_xgb_undersample.joblib"
TUNED_PARAMS_FILE = "tuned_best_params.json"
CALIBRATOR_FILE = "calibrator.joblib"
RESIDUAL_FILE = "amount_residual.joblib"
CHAMPION_CONFIG_FILE = "champion_config.json"   # written by train_model.py (not the drift notebooks' final_config.json)

# Ensemble champion (CatBoost + LightGBM), written by train_ensemble.py.
ENSEMBLE_LGBM_FILE = "ensemble_lgbm.joblib"
ENSEMBLE_CATBOOST_FILE = "ensemble_catboost.cbm"
ENSEMBLE_CALIBRATOR_FILE = "ensemble_calibrator.joblib"
ENSEMBLE_CONFIG_FILE = "ensemble_config.json"
ENSEMBLE_CATEGORIES_FILE = "ensemble_categories.json"

# Text columns: read as strings, never parsed as numbers.
TEXT_COLUMNS = [
    "ProductCD", "card4", "card6", "P_emaildomain", "R_emaildomain",
    "M1", "M2", "M3", "M4", "M5", "M6", "M7", "M8", "M9",
    "id_12", "id_15", "id_16", "id_23", "id_27", "id_28", "id_29",
    "id_30", "id_31", "id_33", "id_34", "id_35", "id_36", "id_37",
    "id_38", "DeviceType", "DeviceInfo", "uid",
]

# Few categories -> one ordinal code.
LOW_CARDINALITY = [
    "ProductCD", "card4", "card6",
    "M1", "M2", "M3", "M4", "M5", "M6", "M7", "M8", "M9",
    "DeviceType",
    "id_12", "id_15", "id_16", "id_23", "id_27", "id_28", "id_29",
    "id_34", "id_35", "id_36", "id_37", "id_38",
]

# Many categories -> how often the value appeared in train.
HIGH_CARDINALITY = [
    "card1", "card2", "card3", "card5", "addr1",
    "P_emaildomain", "R_emaildomain", "DeviceInfo",
    "id_30", "id_31", "id_33",
]

# The upload must contain these; everything else may be missing.
REQUIRED_COLUMNS = [TIME_COL, AMOUNT_COL, "ProductCD", "card1"]

# Defaults of the tuned champion (best config from the tuning search).
DEFAULT_XGB_PARAMS = {
    "subsample": 1.0, "reg_lambda": 5.0, "n_estimators": 200, "min_child_weight": 1,
    "max_depth": 8, "learning_rate": 0.1, "colsample_bytree": 0.5,
}
DEFAULT_UNDER_RATIO = 0.1
