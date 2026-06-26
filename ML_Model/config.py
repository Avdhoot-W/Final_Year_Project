"""
config.py — Central configuration for the AQI ML Pipeline.

All paths, constants, model hyperparameters and feature toggles
are defined here. No magic strings elsewhere in the codebase.
"""

from pathlib import Path

# ── Directory Layout ──────────────────────────────────────────────────────────
BASE_DIR     = Path(__file__).resolve().parent
DATASET_DIR  = BASE_DIR / "dataset"
REPORTS_DIR  = BASE_DIR / "reports"
MODELS_DIR   = BASE_DIR / "models"

# Ensure output dirs exist
REPORTS_DIR.mkdir(parents=True, exist_ok=True)
MODELS_DIR.mkdir(parents=True, exist_ok=True)

# ── Dataset ────────────────────────────────────────────────────────────────────
# Primary Pune IITM station files (preferred over UUID files)
PUNE_STATION_FILES = {
    "Alandi":   "pune-alandi-iitm-2024-25.csv",
    "Bhosari":  "pune-bhosari-iitm-2024-25.csv",
    "Hadapsar": "pune-hadapsar-iitm-2024-25.csv",
}

# ── Column Mapping: raw CSV → canonical name ──────────────────────────────────
# Each entry: canonical_name -> [substring_patterns to match in lower-case column name]
COLUMN_MAP = {
    "Timestamp":   ["timestamp"],
    "StationName": ["station name"],
    "PM25":        ["pm2.5"],
    "PM10":        ["pm10"],
    "NO":          ["no ("],          # avoid matching NO2, NOx
    "NO2":         ["no2"],
    "NOx":         ["nox"],
    "NH3":         ["nh3"],
    "SO2":         ["so2"],
    "CO":          ["co (mg"],
    "Ozone":       ["ozone"],
    "Benzene":     ["benzene"],
    "Toluene":     ["toluene"],
    "Xylene":      ["xylene ("],      # raw Xylene only
    "Temperature": ["at ("],          # Ambient Temperature
    "Humidity":    ["rh ("],
    "WindSpeed":   ["ws (m/s)"],
    "WindDir":     ["wd (deg)"],
    "Rainfall":    ["rf (mm)"],
    "SolarRad":    ["sr (w"],
    "BaroPressure":["bp (mm"],
}

# ── Features used in modeling ─────────────────────────────────────────────────
# These are selected after data inspection (columns that actually exist + have data)
CORE_POLLUTANT_FEATURES = ["PM25", "PM10", "NO2", "CO", "Ozone"]
OPTIONAL_FEATURES       = ["NO", "NOx", "Benzene"]  # used if <30% missing
TIME_FEATURES           = ["Hour", "DayOfWeek", "Month", "Season"]
ENGINEERED_FEATURES     = ["TrafficProxy", "PM25_PM10_Ratio", "AQI_Lag1", "AQI_Roll3"]

TARGET_COL = "AQI"

# ── Missing Value Thresholds ───────────────────────────────────────────────────
DROP_COL_THRESHOLD  = 0.50   # Drop column if >50% missing
IMPUTE_THRESHOLD    = 0.30   # Impute if <=30% missing

# ── Outlier Treatment ─────────────────────────────────────────────────────────
IQR_MULTIPLIER = 2.0          # cap at Q1 - k*IQR and Q3 + k*IQR (winsorization)

# ── Train/Val/Test Split ──────────────────────────────────────────────────────
TRAIN_FRAC = 0.70
VAL_FRAC   = 0.15
TEST_FRAC  = 0.15              # TEST_FRAC = 1 - TRAIN_FRAC - VAL_FRAC

# ── Model Hyperparameter Grids ────────────────────────────────────────────────
RF_PARAM_GRID = {
    "n_estimators":    [100, 200, 300],
    "max_depth":       [10, 15, 20, None],
    "min_samples_split": [2, 5],
    "min_samples_leaf":  [1, 2],
}

RF_FAST_GRID = {       # Used when dataset is large (>30k rows)
    "n_estimators":    [100, 200],
    "max_depth":       [15, 20],
    "min_samples_split": [2, 5],
}

XGB_PARAM_GRID = {
    "n_estimators":    [100, 200],
    "max_depth":       [5, 7, 9],
    "learning_rate":   [0.05, 0.1],
    "subsample":       [0.8, 1.0],
}

CV_FOLDS = 5

# ── Reproducibility ───────────────────────────────────────────────────────────
RANDOM_SEED = 42

# ── Output File Names ─────────────────────────────────────────────────────────
MODEL_PKL        = MODELS_DIR / "aqi_predictor.pkl"
SCALER_PKL       = MODELS_DIR / "scaler.pkl"
FEATURE_LIST_PKL = MODELS_DIR / "feature_list.pkl"
METRICS_JSON     = MODELS_DIR / "metrics.json"
METADATA_JSON    = MODELS_DIR / "training_metadata.json"
CLEANED_CSV      = MODELS_DIR / "cleaned_dataset.csv"

# Plot file names (saved to REPORTS_DIR)
PLOT_CORRELATION     = "correlation_matrix.png"
PLOT_AQI_DIST        = "aqi_distribution.png"
PLOT_POLLUTANT_DIST  = "pollutant_distributions.png"
PLOT_TIME_TRENDS     = "hourly_daily_trends.png"
PLOT_FEATURE_IMP     = "feature_importance.png"
PLOT_ACTUAL_PRED     = "actual_vs_predicted.png"
PLOT_RESIDUALS       = "residuals.png"
PLOT_CV_SCORES       = "cross_validation_scores.png"
