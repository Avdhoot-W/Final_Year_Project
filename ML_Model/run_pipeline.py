"""
run_pipeline.py -- Single entry point to run the complete AQI ML pipeline.

Usage:
    python run_pipeline.py

Flow:
    1. Preprocessing   -> clean dataset + chronological split
    2. Feature Eng.    -> lag/rolling/ratio features, zone encoding
    3. Training        -> LR baseline + Random Forest + optional XGBoost
    4. Evaluation      -> EDA plots + model plots + summary report

All outputs saved to ML_Model/models/ and ML_Model/reports/.
"""

import logging
import sys
import time

import numpy as np

logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s %(levelname)s: %(message)s",
    datefmt="%H:%M:%S",
)
log = logging.getLogger(__name__)


def main():
    log.info("===================================================")
    log.info(" AQI FORECASTING - FULL ML PIPELINE")
    log.info("===================================================")
    pipeline_start = time.time()

    # -- Step 1: Data Preprocessing -------------------------------------------
    from data_preprocessing import run_preprocessing
    train, val, test, base_features, df_clean = run_preprocessing()

    # -- Step 2: Feature Engineering -----------------------------------------
    from feature_engineering import engineer_features, build_feature_matrix, get_all_feature_cols
    train, val, test = engineer_features(train, val, test)

    # Collect all numeric feature columns
    feature_cols = get_all_feature_cols(train)
    log.info(f"Total features after engineering: {len(feature_cols)}")

    # Build X / y arrays with StandardScaler fit on training only
    X_train, y_train, X_val, y_val, X_test, y_test, scaler, final_features = \
        build_feature_matrix(train, val, test, feature_cols, scale=True)

    log.info(f"X_train: {X_train.shape}  y_train range: [{y_train.min():.1f}, {y_train.max():.1f}]")

    # -- Step 3: Model Training -----------------------------------------------
    from train_model import run_training
    best_model, all_metrics, best_model_name, all_trained_models = run_training(
        X_train, y_train, X_val, y_val, X_test, y_test,
        feature_cols=final_features,
        dataset_size=len(y_train),
    )

    # -- Step 4: Evaluation & Reports -----------------------------------------
    from evaluate_model import run_evaluation
    run_evaluation(
        best_model=best_model,
        best_model_name=best_model_name,
        all_metrics=all_metrics,
        X_train=X_train, y_train=y_train,
        X_val=X_val,     y_val=y_val,
        X_test=X_test,   y_test=y_test,
        feature_cols=final_features,
        df_clean=df_clean,
    )

    elapsed = time.time() - pipeline_start
    log.info(f"\n[DONE] Pipeline complete in {elapsed/60:.1f} min")
    log.info(f"   Best model:   {best_model_name}")
    log.info(f"   Val RMSE:     {all_metrics[best_model_name]['val']['RMSE']:.3f}")
    log.info(f"   Val R2:       {all_metrics[best_model_name]['val']['R2']:.4f}")
    log.info(f"   Test RMSE:    {all_metrics[best_model_name]['test']['RMSE']:.3f}")
    log.info(f"   Test R2:      {all_metrics[best_model_name]['test']['R2']:.4f}")
    log.info("   Model saved -> ML_Model/models/aqi_predictor.pkl")


if __name__ == "__main__":
    main()
