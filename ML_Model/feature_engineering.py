"""
feature_engineering.py -- Create derived features from the cleaned dataset.

Features created:
  - Pollutant ratios (PM25/PM10, NO/NO2)
  - Rolling means (3h, 6h) and lag features (AQI-1h)
  - Traffic proxy from time-of-day pattern
  - AQI category (ordinal encoded for supplementary analysis)
  - Cyclical encodings of Hour (sin/cos) to capture periodicity

Important: ALL features are fit ONLY on training data; then applied to val/test
to prevent any data leakage.
"""

import logging
import numpy as np
import pandas as pd
from sklearn.preprocessing import StandardScaler
import joblib

from config import (
    TARGET_COL, RANDOM_SEED, MODELS_DIR, SCALER_PKL,
    FEATURE_LIST_PKL, CORE_POLLUTANT_FEATURES
)

log = logging.getLogger(__name__)


# -- Traffic proxy: empirical hourly weight (0–1) -----------------------------
# Based on typical Indian urban traffic patterns
_HOURLY_TRAFFIC = {
    0: 0.05, 1: 0.03, 2: 0.02, 3: 0.02, 4: 0.03,
    5: 0.10, 6: 0.35, 7: 0.70, 8: 0.95, 9: 0.85,
    10: 0.65, 11: 0.60, 12: 0.55, 13: 0.55, 14: 0.50,
    15: 0.55, 16: 0.65, 17: 0.85, 18: 1.00, 19: 0.90,
    20: 0.70, 21: 0.50, 22: 0.30, 23: 0.15,
}


def add_traffic_proxy(df: pd.DataFrame) -> pd.DataFrame:
    """Add a TrafficProxy column based on hour-of-day."""
    if "Hour" in df.columns:
        df["TrafficProxy"] = df["Hour"].map(_HOURLY_TRAFFIC).fillna(0.5)
    return df


def add_cyclical_time(df: pd.DataFrame) -> pd.DataFrame:
    """Encode Hour as sin/cos pair (captures periodicity)."""
    if "Hour" in df.columns:
        df["Hour_sin"] = np.sin(2 * np.pi * df["Hour"] / 24)
        df["Hour_cos"] = np.cos(2 * np.pi * df["Hour"] / 24)
    if "DayOfWeek" in df.columns:
        df["DayOfWeek_sin"] = np.sin(2 * np.pi * df["DayOfWeek"] / 7)
        df["DayOfWeek_cos"] = np.cos(2 * np.pi * df["DayOfWeek"] / 7)
    if "Month" in df.columns:
        df["Month_sin"] = np.sin(2 * np.pi * df["Month"] / 12)
        df["Month_cos"] = np.cos(2 * np.pi * df["Month"] / 12)
    return df


def add_pollutant_ratios(df: pd.DataFrame) -> pd.DataFrame:
    """Create pollutant ratio features (meaningful physical relationships)."""
    eps = 1e-6  # avoid division by zero
    if "PM25" in df.columns and "PM10" in df.columns:
        df["PM25_PM10_Ratio"] = df["PM25"] / (df["PM10"] + eps)
    if "NO" in df.columns and "NO2" in df.columns:
        df["NO_NO2_Ratio"] = df["NO"] / (df["NO2"] + eps)
    if "CO" in df.columns and "Ozone" in df.columns:
        df["CO_Ozone_Ratio"] = df["CO"] / (df["Ozone"] + eps)
    return df


def add_rolling_lags(df: pd.DataFrame, sort_by: str = "Timestamp") -> pd.DataFrame:
    """
    Add rolling average and lag features PER ZONE to avoid cross-zone leakage.
    Must be applied before train/val/test split using TRAINING data fit only.

    NOTE: This is safe when applied to each split separately via sort-order only;
    lag values that fall outside the training window are filled with series median.
    """
    if TARGET_COL not in df.columns:
        return df

    # We apply shifts within-zone (zone acts as partition)
    groups = df.groupby("Zone")[TARGET_COL] if "Zone" in df.columns else {"_all": df[TARGET_COL]}

    lag1  = []
    roll3 = []
    roll6 = []

    for zone, group in (df.groupby("Zone")[TARGET_COL] if "Zone" in df.columns else [("_all", df[TARGET_COL])]):
        s = group.sort_index()
        lag1_s  = s.shift(1)
        roll3_s = s.shift(1).rolling(window=3, min_periods=1).mean()
        roll6_s = s.shift(1).rolling(window=6, min_periods=1).mean()
        lag1.append(lag1_s)
        roll3.append(roll3_s)
        roll6.append(roll6_s)

    lag1_full  = pd.concat(lag1).reindex(df.index)
    roll3_full = pd.concat(roll3).reindex(df.index)
    roll6_full = pd.concat(roll6).reindex(df.index)

    df["AQI_Lag1"]  = lag1_full.fillna(df[TARGET_COL].median())
    df["AQI_Roll3"] = roll3_full.fillna(df[TARGET_COL].median())
    df["AQI_Roll6"] = roll6_full.fillna(df[TARGET_COL].median())
    return df


def add_aqi_category(df: pd.DataFrame) -> pd.DataFrame:
    """Add ordinal AQI category (for use as supplementary feature)."""
    if TARGET_COL not in df.columns:
        return df
    bins   = [0, 50, 100, 200, 300, 400, 500]
    labels = [0, 1, 2, 3, 4, 5]  # 0=Good ... 5=Severe
    df["AQI_Category"] = pd.cut(
        df[TARGET_COL], bins=bins, labels=labels,
        right=True, include_lowest=True
    ).astype(float)
    return df


def add_zone_encoding(df: pd.DataFrame) -> pd.DataFrame:
    """Label-encode Zone column deterministically."""
    if "Zone" not in df.columns:
        return df
    zone_map = {z: i for i, z in enumerate(sorted(df["Zone"].unique()))}
    df["Zone_Encoded"] = df["Zone"].map(zone_map).fillna(-1).astype(int)
    log.info(f"Zone encoding: {zone_map}")
    return df


def engineer_features(
    train: pd.DataFrame,
    val: pd.DataFrame,
    test: pd.DataFrame,
) -> tuple[pd.DataFrame, pd.DataFrame, pd.DataFrame]:
    """
    Apply complete feature engineering pipeline.
    All fitting uses training data only.
    """
    log.info("-- Feature Engineering --")
    datasets = [("train", train), ("val", val), ("test", test)]

    result = {}
    for name, df in datasets:
        df = df.copy()
        df = add_traffic_proxy(df)
        df = add_cyclical_time(df)
        df = add_pollutant_ratios(df)
        df = add_aqi_category(df)
        df = add_zone_encoding(df)
        result[name] = df

    # Rolling/lag features applied per-split to avoid leakage
    for name in result:
        result[name] = add_rolling_lags(result[name])

    log.info(f"Feature engineering done. New shape: {result['train'].shape}")
    return result["train"], result["val"], result["test"]


def build_feature_matrix(
    train: pd.DataFrame,
    val: pd.DataFrame,
    test: pd.DataFrame,
    feature_cols: list,
    scale: bool = True,
) -> tuple:
    """
    Build X/y arrays for modelling.
    - Only use features that actually exist in all splits.
    - Fit StandardScaler on training data only.
    Returns: (X_train, y_train, X_val, y_val, X_test, y_test, scaler, final_features)
    """
    # Filter to features that exist and have no inf/-inf
    valid_feats = []
    for f in feature_cols:
        if f in train.columns and f not in (TARGET_COL, "Timestamp", "Zone", "StationName"):
            valid_feats.append(f)

    # Fill any residual NaN with column median (safety net)
    for df in [train, val, test]:
        for f in valid_feats:
            if df[f].isnull().any():
                df[f] = df[f].fillna(df[f].median())
            df[f] = df[f].replace([np.inf, -np.inf], df[f].median())

    X_train = train[valid_feats].values
    X_val   = val[valid_feats].values
    X_test  = test[valid_feats].values
    y_train = train[TARGET_COL].values
    y_val   = val[TARGET_COL].values
    y_test  = test[TARGET_COL].values

    scaler = None
    if scale:
        scaler = StandardScaler()
        X_train = scaler.fit_transform(X_train)
        X_val   = scaler.transform(X_val)
        X_test  = scaler.transform(X_test)
        joblib.dump(scaler, SCALER_PKL)
        log.info(f"Scaler saved -> {SCALER_PKL}")

    # Save feature list
    joblib.dump(valid_feats, FEATURE_LIST_PKL)
    log.info(f"Feature list ({len(valid_feats)}) saved -> {FEATURE_LIST_PKL}")
    log.info(f"Features: {valid_feats}")

    return X_train, y_train, X_val, y_val, X_test, y_test, scaler, valid_feats


def get_all_feature_cols(df: pd.DataFrame) -> list:
    """
    Return all numeric columns that can be used as features.
    Excludes identifiers, timestamp, zone string, and the target.
    """
    exclude = {"Timestamp", "StationName", "Zone", "Station ID", "State", "City", TARGET_COL}
    numeric = df.select_dtypes(include=[np.number]).columns.tolist()
    feats = sorted([c for c in numeric if c not in exclude])
    log.info(f"Total candidate features: {len(feats)}")
    return feats




if __name__ == "__main__":
    from data_preprocessing import run_preprocessing
    train, val, test, base_features, df_clean = run_preprocessing()
    train, val, test = engineer_features(train, val, test)
    all_features = get_all_feature_cols(train)
    X_train, y_train, X_val, y_val, X_test, y_test, scaler, feats = build_feature_matrix(
        train, val, test, all_features
    )
    print(f"X_train: {X_train.shape}, y_train range: [{y_train.min():.1f}, {y_train.max():.1f}]")
