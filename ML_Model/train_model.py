"""
train_model.py -- Train, tune and select the best AQI regression model.

Models trained:
  1. Linear Regression (baseline)
  2. Random Forest Regressor (primary, with GridSearchCV)
  3. XGBoost Regressor (optional, activated if RF R2 < 0.90)

All training uses 5-fold cross-validation on the training set.
Best model is selected by lowest RMSE + highest R2.
Results are logged and saved to models/ directory.
"""

import json
import logging
import time
import warnings
from pathlib import Path

import joblib
import numpy as np
from sklearn.linear_model import LinearRegression
from sklearn.ensemble import RandomForestRegressor
from sklearn.model_selection import (
    GridSearchCV, RandomizedSearchCV, KFold, cross_val_score
)
from sklearn.metrics import mean_absolute_error, mean_squared_error, r2_score

from config import (
    RANDOM_SEED, CV_FOLDS, MODEL_PKL, MODELS_DIR,
    RF_PARAM_GRID, RF_FAST_GRID, XGB_PARAM_GRID,
    METADATA_JSON, METRICS_JSON,
)

warnings.filterwarnings("ignore")
log = logging.getLogger(__name__)


def _rmse(y_true: np.ndarray, y_pred: np.ndarray) -> float:
    return float(np.sqrt(mean_squared_error(y_true, y_pred)))


def evaluate_split(y_true, y_pred, prefix: str) -> dict:
    """Compute MAE / RMSE / R2 and return a dict."""
    mae  = float(mean_absolute_error(y_true, y_pred))
    rmse = _rmse(y_true, y_pred)
    r2   = float(r2_score(y_true, y_pred))
    log.info(f"  {prefix:12s} -> MAE={mae:.3f}  RMSE={rmse:.3f}  R2={r2:.4f}")
    return {"MAE": mae, "RMSE": rmse, "R2": r2}


def train_linear_regression(X_train, y_train) -> LinearRegression:
    log.info("-- Training Linear Regression (baseline) --")
    lr = LinearRegression()
    lr.fit(X_train, y_train)
    return lr


def train_random_forest(
    X_train, y_train,
    fast: bool = False,
    use_random_search: bool = False
) -> RandomForestRegressor:
    """
    Train Random Forest with GridSearchCV or RandomizedSearchCV.
    `fast` uses a smaller grid for datasets > 30k rows.
    """
    log.info("-- Training Random Forest Regressor (GridSearchCV) --")
    param_grid = RF_FAST_GRID if fast else RF_PARAM_GRID

    base = RandomForestRegressor(
        random_state=RANDOM_SEED, n_jobs=-1, oob_score=True
    )
    cv = KFold(n_splits=CV_FOLDS, shuffle=False)  # time-aware: no shuffle

    if use_random_search:
        search = RandomizedSearchCV(
            base, param_grid, n_iter=20,
            cv=cv, scoring="neg_root_mean_squared_error",
            n_jobs=-1, random_state=RANDOM_SEED, verbose=1,
        )
    else:
        search = GridSearchCV(
            base, param_grid,
            cv=cv, scoring="neg_root_mean_squared_error",
            n_jobs=-1, verbose=1, refit=True,
        )

    search.fit(X_train, y_train)
    log.info(f"  Best params: {search.best_params_}")
    log.info(f"  Best CV RMSE: {-search.best_score_:.3f}")
    return search.best_estimator_


def train_xgboost(X_train, y_train) -> object:
    """Train XGBoost with RandomizedSearchCV (optional model)."""
    try:
        from xgboost import XGBRegressor
    except ImportError:
        log.warning("XGBoost not installed; skipping. Install with: pip install xgboost")
        return None

    log.info("-- Training XGBoost Regressor (RandomizedSearchCV) --")
    base = XGBRegressor(
        random_state=RANDOM_SEED, n_jobs=-1,
        objective="reg:squarederror", verbosity=0,
    )
    cv = KFold(n_splits=CV_FOLDS, shuffle=False)

    search = RandomizedSearchCV(
        base, XGB_PARAM_GRID, n_iter=16,
        cv=cv, scoring="neg_root_mean_squared_error",
        n_jobs=-1, random_state=RANDOM_SEED, verbose=1,
    )
    search.fit(X_train, y_train)
    log.info(f"  Best XGB params: {search.best_params_}")
    log.info(f"  Best XGB CV RMSE: {-search.best_score_:.3f}")
    return search.best_estimator_


def cross_validate_model(model, X_train, y_train) -> dict:
    """Report 5-fold CV mean +/- std for RMSE and R2."""
    cv = KFold(n_splits=CV_FOLDS, shuffle=False)

    rmse_scores = np.sqrt(-cross_val_score(
        model, X_train, y_train,
        cv=cv, scoring="neg_mean_squared_error", n_jobs=-1
    ))
    r2_scores = cross_val_score(
        model, X_train, y_train,
        cv=cv, scoring="r2", n_jobs=-1
    )
    log.info(f"  CV RMSE: {rmse_scores.mean():.3f} +/- {rmse_scores.std():.3f}")
    log.info(f"  CV R2:   {r2_scores.mean():.4f} +/- {r2_scores.std():.4f}")
    return {
        "cv_rmse_mean": float(rmse_scores.mean()),
        "cv_rmse_std":  float(rmse_scores.std()),
        "cv_r2_mean":   float(r2_scores.mean()),
        "cv_r2_std":    float(r2_scores.std()),
        "cv_fold_rmses": rmse_scores.tolist(),
    }


def select_best_model(models_metrics: dict) -> str:
    """
    Select best model by:
      1. Lowest RMSE on validation set
      2. Highest R2 (tie-breaker)
    Returns the model name.
    """
    best = min(
        models_metrics.items(),
        key=lambda kv: (kv[1]["val"]["RMSE"], -kv[1]["val"]["R2"])
    )
    name = best[0]
    log.info(f"\n* Best model: {name}  (Val RMSE={best[1]['val']['RMSE']:.3f}, R2={best[1]['val']['R2']:.4f})")
    return name


def save_model_artifacts(
    model, model_name: str, feature_cols: list,
    best_params: dict, metrics: dict,
    train_size: int, val_size: int, test_size: int,
    training_seconds: float,
):
    """Save model, metadata, and metrics JSON."""
    joblib.dump(model, MODEL_PKL)
    log.info(f"Model saved -> {MODEL_PKL}")

    metadata = {
        "model_name":       model_name,
        "model_version":    "1.0",
        "features":         feature_cols,
        "n_features":       len(feature_cols),
        "best_params":      best_params,
        "train_size":       train_size,
        "val_size":         val_size,
        "test_size":        test_size,
        "training_seconds": round(training_seconds, 1),
        "random_seed":      RANDOM_SEED,
        "target":           "AQI",
        "dataset":          "Pune IITM 2024-25 (Alandi, Bhosari, Hadapsar)",
        "aqi_method":       "CPCB sub-index max",
    }
    with open(METADATA_JSON, "w") as f:
        json.dump(metadata, f, indent=2)

    with open(METRICS_JSON, "w") as f:
        json.dump(metrics, f, indent=2)

    log.info(f"Metadata  -> {METADATA_JSON}")
    log.info(f"Metrics   -> {METRICS_JSON}")


def run_training(
    X_train, y_train,
    X_val, y_val,
    X_test, y_test,
    feature_cols: list,
    dataset_size: int,
) -> tuple:
    """
    Full training pipeline entry point.
    Returns (best_model, all_metrics, best_model_name).
    """
    log.info("======= MODEL TRAINING =======")
    t_start = time.time()

    all_metrics  = {}
    trained_models = {}

    # 1. Linear Regression (fast, always run)
    lr = train_linear_regression(X_train, y_train)
    trained_models["LinearRegression"] = lr
    all_metrics["LinearRegression"] = {
        "val":  evaluate_split(y_val,  lr.predict(X_val),  "LR  val"),
        "test": evaluate_split(y_test, lr.predict(X_test), "LR  test"),
        "cv":   cross_validate_model(lr, X_train, y_train),
        "params": {},
    }

    # 2. Random Forest (use fast grid if large dataset)
    use_fast = dataset_size > 40_000
    rf = train_random_forest(X_train, y_train, fast=use_fast)
    trained_models["RandomForest"] = rf
    rf_cv = cross_validate_model(rf, X_train, y_train)
    all_metrics["RandomForest"] = {
        "val":  evaluate_split(y_val,  rf.predict(X_val),  "RF  val"),
        "test": evaluate_split(y_test, rf.predict(X_test), "RF  test"),
        "cv":   rf_cv,
        "params": rf.get_params(),
        "oob_score": float(rf.oob_score_) if hasattr(rf, "oob_score_") else None,
    }

    # 3. XGBoost -- if RF val R2 < 0.90 or RF val RMSE too high
    rf_val_r2 = all_metrics["RandomForest"]["val"]["R2"]
    if rf_val_r2 < 0.90:
        log.info(f"RF R2={rf_val_r2:.4f} < 0.90 -> trying XGBoost")
        xgb = train_xgboost(X_train, y_train)
        if xgb is not None:
            trained_models["XGBoost"] = xgb
            all_metrics["XGBoost"] = {
                "val":  evaluate_split(y_val,  xgb.predict(X_val),  "XGB val"),
                "test": evaluate_split(y_test, xgb.predict(X_test), "XGB test"),
                "cv":   cross_validate_model(xgb, X_train, y_train),
                "params": xgb.get_params(),
            }
    else:
        log.info(f"RF R2={rf_val_r2:.4f} >= 0.90 -> XGBoost skipped")

    elapsed = time.time() - t_start

    # Select best model
    best_name  = select_best_model(all_metrics)
    best_model = trained_models[best_name]
    best_params = all_metrics[best_name].get("params", {})

    # Save FIRST (before print, so model is persisted even if print fails)
    save_model_artifacts(
        model=best_model,
        model_name=best_name,
        feature_cols=feature_cols,
        best_params=best_params,
        metrics=all_metrics,
        train_size=len(y_train),
        val_size=len(y_val),
        test_size=len(y_test),
        training_seconds=elapsed,
    )

    # Print model selection reasoning
    _print_selection_reasoning(all_metrics, best_name)

    return best_model, all_metrics, best_name, trained_models


def _print_selection_reasoning(all_metrics: dict, best_name: str):
    """Print a readable model comparison table (ASCII only for Windows compat)."""
    SEP = "=" * 65
    SUB = "-" * 65
    print("\n" + SEP)
    print(f"{'MODEL':<20} {'Val RMSE':>10} {'Val R2':>8} {'CV RMSE':>10} {'CV R2':>8}")
    print(SUB)
    for name, m in all_metrics.items():
        marker = " <- BEST" if name == best_name else ""
        cv = m.get("cv", {})
        print(
            f"{name:<20} "
            f"{m['val']['RMSE']:>10.3f} "
            f"{m['val']['R2']:>8.4f} "
            f"{cv.get('cv_rmse_mean', float('nan')):>10.3f} "
            f"{cv.get('cv_r2_mean', float('nan')):>8.4f}"
            f"{marker}"
        )
    print(SEP)
    print(f"\nSelection criteria: Lowest Val RMSE + Highest Val R2")
    print(f"Chosen model: {best_name}")

    # Overfitting check
    best = all_metrics[best_name]
    cv_rmse = best.get("cv", {}).get("cv_rmse_mean", None)
    if cv_rmse:
        gap = abs(best["val"]["RMSE"] - cv_rmse)
        flag = "[!!] possible overfit" if gap > 5 else "[OK] stable"
        print(f"Overfitting gap (|Val RMSE - CV RMSE|): {gap:.3f}  {flag}")
