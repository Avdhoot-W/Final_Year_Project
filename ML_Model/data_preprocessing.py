"""
data_preprocessing.py -- Auto-detect, load, clean and split the AQI dataset.

Steps:
  1. Auto-detect and load all valid Pune IITM CSVs from `dataset/`
  2. Canonicalise column names (no hardcoded strings)
  3. Parse timestamps and extract time features
  4. Compute CPCB AQI from pollutant sub-indices if no AQI column exists
  5. Handle missing values (drop if >50%, impute median otherwise)
  6. Winsorise outliers via IQR method
  7. Remove duplicates
  8. Return time-aware train / val / test splits
"""

import os
import json
import logging
import warnings
from pathlib import Path
from typing import Optional

import numpy as np
import pandas as pd

from config import (
    DATASET_DIR, COLUMN_MAP, TARGET_COL,
    DROP_COL_THRESHOLD, IMPUTE_THRESHOLD, IQR_MULTIPLIER,
    TRAIN_FRAC, VAL_FRAC, RANDOM_SEED, CLEANED_CSV,
    MODELS_DIR,
)

warnings.filterwarnings("ignore")
logging.basicConfig(level=logging.INFO, format="%(levelname)s: %(message)s")
log = logging.getLogger(__name__)

# -- CPCB Sub-Index Breakpoints ------------------------------------------------
# Format: { pollutant: [(c_low, c_high, I_low, I_high), ...] }
# Source: CPCB AQI Manual (India), 2014 revision
CPCB_BREAKPOINTS = {
    "PM25": [
        (0, 30, 0, 50), (30, 60, 51, 100), (60, 90, 101, 200),
        (90, 120, 201, 300), (120, 250, 301, 400), (250, 500, 401, 500),
    ],
    "PM10": [
        (0, 50, 0, 50), (50, 100, 51, 100), (100, 250, 101, 200),
        (250, 350, 201, 300), (350, 430, 301, 400), (430, 600, 401, 500),
    ],
    "NO2": [
        (0, 40, 0, 50), (40, 80, 51, 100), (80, 180, 101, 200),
        (180, 280, 201, 300), (280, 400, 301, 400), (400, 800, 401, 500),
    ],
    "CO": [
        (0, 1, 0, 50), (1, 2, 51, 100), (2, 10, 101, 200),
        (10, 17, 201, 300), (17, 34, 301, 400), (34, 50, 401, 500),
    ],
    "Ozone": [
        (0, 50, 0, 50), (50, 100, 51, 100), (100, 168, 101, 200),
        (168, 208, 201, 300), (208, 748, 301, 400), (748, 1000, 401, 500),
    ],
    "SO2": [
        (0, 40, 0, 50), (40, 80, 51, 100), (80, 380, 101, 200),
        (380, 800, 201, 300), (800, 1600, 301, 400), (1600, 2100, 401, 500),
    ],
    "NH3": [
        (0, 200, 0, 50), (200, 400, 51, 100), (400, 800, 101, 200),
        (800, 1200, 201, 300), (1200, 1800, 301, 400), (1800, 2400, 401, 500),
    ],
}


def _sub_index(value: float, pollutant: str) -> Optional[float]:
    """Compute CPCB sub-index for one pollutant value."""
    if pd.isna(value) or pollutant not in CPCB_BREAKPOINTS:
        return np.nan
    for c_lo, c_hi, I_lo, I_hi in CPCB_BREAKPOINTS[pollutant]:
        if c_lo <= value <= c_hi:
            return I_lo + (I_hi - I_lo) / (c_hi - c_lo) * (value - c_lo)
    # Extrapolate beyond highest breakpoint
    bp = CPCB_BREAKPOINTS[pollutant]
    c_lo, c_hi, I_lo, I_hi = bp[-1]
    return min(500.0, I_lo + (I_hi - I_lo) / (c_hi - c_lo) * (value - c_lo))


def compute_cpcb_aqi(df: pd.DataFrame) -> pd.Series:
    """
    Compute AQI as max sub-index over all available pollutants.
    Requires at least one of PM25 / PM10 / NO2.
    """
    pollutants = [p for p in CPCB_BREAKPOINTS.keys() if p in df.columns]
    if not pollutants:
        raise ValueError("No CPCB-compatible pollutant columns found.")

    sub_indices = pd.DataFrame(index=df.index)
    for p in pollutants:
        sub_indices[p] = df[p].apply(lambda v: _sub_index(v, p))

    # AQI = maximum sub-index; require at least 3 non-null to be meaningful
    aqi = sub_indices.max(axis=1)
    # Mark rows where fewer than 3 sub-indices are available as NaN
    valid_count = sub_indices.notna().sum(axis=1)
    aqi[valid_count < 3] = np.nan
    return aqi.round(2)


def _canonical_name(raw_col: str) -> str:
    """Map a raw CSV column name to a canonical name using COLUMN_MAP."""
    lower = raw_col.lower().strip()
    for canon, patterns in COLUMN_MAP.items():
        for pat in patterns:
            if pat in lower:
                return canon
    return raw_col  # keep original if no match


def _load_single_csv(fpath: Path) -> Optional[pd.DataFrame]:
    """Try to load and canonicalise one CSV file."""
    for enc in ("utf-8", "latin-1", "cp1252"):
        try:
            raw = pd.read_csv(fpath, encoding=enc, low_memory=False)
            # Rename columns
            raw.columns = [_canonical_name(c) for c in raw.columns]
            # Keep only canonically mapped or recognisable columns
            known = set(COLUMN_MAP.keys())
            keep = [c for c in raw.columns if c in known]
            if len(keep) < 3:
                log.debug(f"Skipping {fpath.name}: too few recognisable columns ({keep})")
                return None
            df = raw[keep].copy()
            # Deduplicate columns: keep first occurrence only
            df = df.loc[:, ~df.columns.duplicated(keep="first")]
            log.info(f"  Loaded {fpath.name}: {df.shape}  cols={df.columns.tolist()}")
            return df
        except Exception as e:
            continue
    log.warning(f"Could not load {fpath.name}")
    return None


def load_all_datasets(dataset_dir: Path = DATASET_DIR) -> pd.DataFrame:
    """
    Load all valid Pune IITM CSVs, add a Zone column, and combine.
    UUID/pivot-format CSVs are automatically skipped.
    Returns a merged DataFrame.
    """
    from config import PUNE_STATION_FILES

    frames = []
    for zone, filename in PUNE_STATION_FILES.items():
        fpath = dataset_dir / filename
        if not fpath.exists():
            # Try case-insensitive search
            matches = [f for f in dataset_dir.iterdir() if f.name.lower().startswith("pune")]
            candidates = [f for f in matches if zone.lower() in f.name.lower()]
            if not candidates:
                log.warning(f"File not found for zone {zone}: {filename}")
                continue
            fpath = candidates[0]
        df = _load_single_csv(fpath)
        if df is not None:
            df["Zone"] = zone
            frames.append(df)

    if not frames:
        raise FileNotFoundError(f"No valid datasets loaded from {dataset_dir}")

    combined = pd.concat(frames, ignore_index=True)
    # Final dedup of any residual duplicate columns from concat
    combined = combined.loc[:, ~combined.columns.duplicated(keep="first")]
    log.info(f"Combined dataset: {combined.shape}")
    return combined


def _parse_timestamps(df: pd.DataFrame) -> pd.DataFrame:
    """Parse Timestamp column and extract time features."""
    if "Timestamp" not in df.columns:
        log.warning("No Timestamp column found; skipping time feature extraction.")
        return df

    df["Timestamp"] = pd.to_datetime(df["Timestamp"], utc=True, errors="coerce")
    df = df.dropna(subset=["Timestamp"])
    df = df.sort_values("Timestamp").reset_index(drop=True)

    # Extract time features
    df["Hour"]      = df["Timestamp"].dt.hour
    df["DayOfWeek"] = df["Timestamp"].dt.dayofweek   # 0=Monday
    df["Month"]     = df["Timestamp"].dt.month
    df["DayOfYear"] = df["Timestamp"].dt.dayofyear

    # Season: 1=Winter(Dec-Feb), 2=Spring(Mar-May), 3=Monsoon(Jun-Sep), 4=Post-Monsoon(Oct-Nov)
    month_to_season = {12: 1, 1: 1, 2: 1, 3: 2, 4: 2, 5: 2,
                        6: 3, 7: 3, 8: 3, 9: 3, 10: 4, 11: 4}
    df["Season"] = df["Month"].map(month_to_season)
    log.info("Time features extracted: Hour, DayOfWeek, Month, Season, DayOfYear")
    return df


def _drop_high_missing_cols(df: pd.DataFrame) -> pd.DataFrame:
    """Drop columns with > DROP_COL_THRESHOLD fraction missing."""
    missing_frac = df.isnull().mean()
    to_drop = missing_frac[missing_frac > DROP_COL_THRESHOLD].index.tolist()
    # Never drop target or key features
    protected = {TARGET_COL, "PM25", "PM10", "NO2", "CO", "Ozone",
                 "Hour", "DayOfWeek", "Month", "Season", "Zone", "Timestamp"}
    to_drop = [c for c in to_drop if c not in protected]
    if to_drop:
        log.info(f"Dropping {len(to_drop)} cols >50% missing: {to_drop}")
        df = df.drop(columns=to_drop)
    return df


def _impute_missing(df: pd.DataFrame) -> pd.DataFrame:
    """Impute numeric columns with <=IMPUTE_THRESHOLD missing using median per zone."""
    numeric_cols = df.select_dtypes(include=[np.number]).columns.tolist()
    for col in numeric_cols:
        frac = float(df[col].isnull().mean())  # ensure scalar float, not Series
        if 0 < frac <= IMPUTE_THRESHOLD:
            if "Zone" in df.columns:
                df[col] = df.groupby("Zone")[col].transform(
                    lambda s: s.fillna(s.median())
                )
            df[col] = df[col].fillna(df[col].median())
            log.debug(f"  Imputed {col} ({frac:.1%} missing) with median")
    return df


def _winsorise(df: pd.DataFrame, cols: list) -> pd.DataFrame:
    """Cap outliers at Q1-k*IQR and Q3+k*IQR (Winsorization)."""
    k = IQR_MULTIPLIER
    for col in cols:
        if col not in df.columns:
            continue
        Q1, Q3 = df[col].quantile(0.25), df[col].quantile(0.75)
        IQR = Q3 - Q1
        lo, hi = Q1 - k * IQR, Q3 + k * IQR
        # Pollutant values can't be negative
        lo = max(lo, 0)
        n_capped = ((df[col] < lo) | (df[col] > hi)).sum()
        df[col] = df[col].clip(lower=lo, upper=hi)
        if n_capped:
            log.debug(f"  Winsorised {col}: {n_capped} values capped [{lo:.2f}, {hi:.2f}]")
    return df


def clean_data(df: pd.DataFrame) -> pd.DataFrame:
    """
    Full cleaning pipeline:
      1. Parse timestamps + time features
      2. Drop 100% / high-missing columns
      3. Compute AQI (CPCB method)
      4. Impute remaining missing values
      5. Winsorise pollutant outliers
      6. Remove duplicate rows
    """
    log.info("-- Step 1: Parsing timestamps --")
    df = _parse_timestamps(df)

    log.info("-- Step 2: Dropping high-missing columns --")
    df = _drop_high_missing_cols(df)

    log.info("-- Step 3: Computing CPCB AQI --")
    df[TARGET_COL] = compute_cpcb_aqi(df)
    n_before = len(df)
    df = df.dropna(subset=[TARGET_COL])
    log.info(f"  AQI computed; dropped {n_before - len(df)} rows with insufficient pollutant data")

    log.info("-- Step 4: Imputing missing values --")
    df = _impute_missing(df)

    log.info("-- Step 5: Winsorising outliers --")
    pollutant_cols = ["PM25", "PM10", "NO2", "CO", "Ozone", "NO", "NOx", "Benzene", "SO2"]
    existing = [c for c in pollutant_cols if c in df.columns]
    df = _winsorise(df, existing + [TARGET_COL])

    log.info("-- Step 6: Removing duplicates --")
    n_before = len(df)
    subset_cols = [c for c in ["Timestamp", "Zone"] if c in df.columns]
    df = df.drop_duplicates(subset=subset_cols if subset_cols else None)
    log.info(f"  Removed {n_before - len(df)} duplicate rows; remaining: {len(df)}")

    # Final: drop any remaining NaN in pollutant core
    core = [c for c in ["PM25", "PM10", "NO2"] if c in df.columns]
    df = df.dropna(subset=core)

    log.info(f"Final clean dataset shape: {df.shape}")
    return df.reset_index(drop=True)


def time_aware_split(df: pd.DataFrame) -> tuple[pd.DataFrame, pd.DataFrame, pd.DataFrame]:
    """
    Chronological train / val / test split (no shuffling) to avoid leakage.
    Returns (train_df, val_df, test_df).
    """
    n = len(df)
    train_end = int(n * TRAIN_FRAC)
    val_end   = int(n * (TRAIN_FRAC + VAL_FRAC))

    train = df.iloc[:train_end].copy()
    val   = df.iloc[train_end:val_end].copy()
    test  = df.iloc[val_end:].copy()

    log.info(
        f"Split -> Train: {len(train)} | Val: {len(val)} | Test: {len(test)}"
    )
    return train, val, test


def get_feature_cols(df: pd.DataFrame) -> list:
    """
    Auto-detect usable feature columns (excludes target, ID, timestamp cols).
    Returns a sorted list of column names.
    """
    exclude = {"Timestamp", "StationName", "Station ID", "State", "City",
               "Zone", TARGET_COL}
    numeric = df.select_dtypes(include=[np.number]).columns.tolist()
    features = sorted([c for c in numeric if c not in exclude])
    log.info(f"Feature set ({len(features)}): {features}")
    return features


def run_preprocessing() -> tuple:
    """
    Full pipeline entry point.
    Returns (train, val, test, feature_cols, df_cleaned).
    """
    log.info("======= DATA PREPROCESSING =======")
    df_raw = load_all_datasets()
    df_clean = clean_data(df_raw)

    # Save cleaned dataset
    df_clean.to_csv(CLEANED_CSV, index=False)
    log.info(f"Cleaned dataset saved -> {CLEANED_CSV}")

    train, val, test = time_aware_split(df_clean)
    feature_cols = get_feature_cols(train)

    return train, val, test, feature_cols, df_clean


if __name__ == "__main__":
    train, val, test, features, df_clean = run_preprocessing()
    print(f"\nReady to model: {len(features)} features, {len(train)} training rows")
    print("Features:", features)
    print("Target stats (train):\n", train[TARGET_COL].describe())
    