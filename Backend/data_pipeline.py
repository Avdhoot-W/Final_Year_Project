"""
data_pipeline.py — Data ingestion and preprocessing for the AQI system.

Responsibilities
----------------
- Load all three Pune IITM station CSVs
- Clean column names (handles µg/m³ encoding artefacts)
- Compute AQI using CPCB sub-index formula
- Feature engineering (Hour, DayOfWeek, Month, TrafficProxy)
- Chronological train/test split
- StandardScaler fit + save to models/scaler.pkl
"""

from __future__ import annotations

import logging
from pathlib import Path
from typing import Dict, List, Tuple

import joblib
import numpy as np
import pandas as pd
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import StandardScaler

try:
    from .utils import PATHS, compute_aqi_cpcb, setup_logging
except ImportError:
    from utils import PATHS, compute_aqi_cpcb, setup_logging

logger = logging.getLogger("aqi_system.data_pipeline")

# ---------------------------------------------------------------------------
# Column name mappings  (key = canonical name, value = possible partial matches)
# ---------------------------------------------------------------------------
_COL_MAP: Dict[str, List[str]] = {
    "PM25":        ["pm2.5", "pm25"],
    "PM10":        ["pm10"],
    "NO2":         ["no2"],
    "SO2":         ["so2"],
    "CO":          ["co (mg"],          # distinguish from Ozone, NOx
    "O3":          ["ozone"],
    "Temperature": ["at ("],            # Ambient Temperature
    "Humidity":    ["rh ("],            # Relative Humidity
    "WindSpeed":   ["ws (m/s)"],
    "StationName": ["station name"],
    "Timestamp":   ["timestamp"],
}

# Features used in the prediction model
FEATURE_COLS: List[str] = [
    "PM25", "PM10", "NO2", "SO2", "CO", "O3",
    "Temperature", "Humidity", "WindSpeed", "TrafficProxy",
    "Hour", "DayOfWeek", "Month",
]
TARGET_COL: str = "AQI"


def _find_column(df: pd.DataFrame, candidates: List[str]) -> str | None:
    """Return the first df column whose lowercase name contains any candidate string."""
    lower_cols = {c.lower(): c for c in df.columns}
    for candidate in candidates:
        for lower, original in lower_cols.items():
            if candidate in lower:
                return original
    return None


def _rename_columns(df: pd.DataFrame) -> pd.DataFrame:
    """
    Rename raw CSV columns to canonical internal names defined in _COL_MAP.
    Columns not found are silently skipped.
    """
    rename: Dict[str, str] = {}
    for canonical, candidates in _COL_MAP.items():
        found = _find_column(df, candidates)
        if found and found not in rename.values():
            rename[found] = canonical
    return df.rename(columns=rename)


def _load_station_csv(path: Path, zone: str) -> pd.DataFrame:
    """
    Load a single station CSV, clean columns, and tag with Zone.

    Parameters
    ----------
    path : Path
    zone : str  e.g. "Alandi"
    """
    logger.info("Loading %s", path.name)
    # Try UTF-8 first; fall back to latin-1 for byte encoding of µ
    for enc in ("utf-8", "latin-1", "cp1252"):
        try:
            df = pd.read_csv(path, encoding=enc, low_memory=False)
            break
        except UnicodeDecodeError:
            continue
    else:
        raise ValueError(f"Cannot decode {path} with supported encodings.")

    df = _rename_columns(df)
    df["Zone"] = zone
    return df


class DataPipeline:
    """
    End-to-end data preparation pipeline for the Pune AQI system.

    Usage
    -----
    >>> dp = DataPipeline()
    >>> dp.load_data()
    >>> dp.preprocess()
    >>> X_train, X_test, y_train, y_test = dp.get_splits()
    """

    def __init__(self) -> None:
        self.raw_df: pd.DataFrame | None = None
        self.processed_df: pd.DataFrame | None = None
        self.scaler: StandardScaler = StandardScaler()
        self._scaler_fitted: bool = False

    # ------------------------------------------------------------------
    # Public API
    # ------------------------------------------------------------------

    def load_data(self) -> "DataPipeline":
        """Load and merge all three IITM station CSVs."""
        station_files = [
            (PATHS["alandi_csv"],   "Alandi"),
            (PATHS["bhosari_csv"],  "Bhosari"),
            (PATHS["hadapsar_csv"], "Hadapsar"),
        ]
        frames: List[pd.DataFrame] = []
        for path, zone in station_files:
            if not path.exists():
                logger.warning("CSV not found, skipping: %s", path)
                continue
            frames.append(_load_station_csv(path, zone))

        if not frames:
            raise FileNotFoundError("No station CSV files found in data/")

        self.raw_df = pd.concat(frames, ignore_index=True)
        logger.info("Loaded %d rows from %d station(s)", len(self.raw_df), len(frames))
        return self

    def preprocess(self) -> "DataPipeline":
        """
        Clean, compute AQI, engineer features, and scale.

        Steps
        -----
        1. Parse Timestamp → datetime
        2. Fill missing numeric values with column median
        3. Compute AQI via CPCB formula
        4. Add synthetic TrafficProxy (hour-based heuristic)
        5. Extract time features (Hour, DayOfWeek, Month)
        6. Drop rows where AQI is still NaN
        7. Sort chronologically
        """
        if self.raw_df is None:
            raise RuntimeError("Call load_data() first.")

        df = self.raw_df.copy()

        # --- Parse timestamps ------------------------------------------------
        if "Timestamp" in df.columns:
            df["Timestamp"] = pd.to_datetime(df["Timestamp"], utc=True, errors="coerce")
            df = df.dropna(subset=["Timestamp"])
            df = df.sort_values("Timestamp").reset_index(drop=True)
        else:
            logger.warning("No Timestamp column found; skipping time parse.")

        # --- Ensure numeric pollutant columns exist --------------------------
        for col in ["PM25", "PM10", "NO2", "SO2", "CO", "O3",
                    "Temperature", "Humidity", "WindSpeed"]:
            if col not in df.columns:
                logger.warning("Column %s missing; filling with NaN.", col)
                df[col] = np.nan
            else:
                df[col] = pd.to_numeric(df[col], errors="coerce")

        # --- Fill missing values with per-station-column median --------------
        numeric_cols = df.select_dtypes(include=[np.number]).columns.tolist()
        for col in numeric_cols:
            if df[col].isna().any():
                df[col] = df.groupby("Zone")[col].transform(
                    lambda s: s.fillna(s.median())
                )
        # Global fallback for remaining NaNs
        df[numeric_cols] = df[numeric_cols].fillna(df[numeric_cols].median())

        # --- Compute AQI (CPCB formula) --------------------------------------
        df["AQI"] = df.apply(
            lambda r: compute_aqi_cpcb(
                pm25=r.get("PM25", np.nan),
                pm10=r.get("PM10", np.nan),
                no2=r.get("NO2", np.nan),
                so2=r.get("SO2", np.nan),
                co=r.get("CO", np.nan),
                o3=r.get("O3", np.nan),
            ),
            axis=1,
        )

        # --- Synthetic TrafficProxy (0–1, peaks at rush hours) ---------------
        if "Timestamp" in df.columns:
            hour = df["Timestamp"].dt.hour
        else:
            hour = pd.Series(np.zeros(len(df), dtype=int))

        df["TrafficProxy"] = np.clip(
            0.3
            + 0.5 * np.exp(-0.5 * ((hour - 8.5) / 1.5) ** 2)   # morning peak
            + 0.4 * np.exp(-0.5 * ((hour - 17.5) / 1.5) ** 2),  # evening peak
            0, 1,
        )

        # --- Time features ---------------------------------------------------
        if "Timestamp" in df.columns:
            df["Hour"]      = df["Timestamp"].dt.hour
            df["DayOfWeek"] = df["Timestamp"].dt.dayofweek
            df["Month"]     = df["Timestamp"].dt.month
        else:
            df["Hour"] = df["DayOfWeek"] = df["Month"] = 0

        # --- Drop rows with no valid AQI -------------------------------------
        df = df.dropna(subset=["AQI"]).reset_index(drop=True)
        logger.info("After preprocessing: %d valid rows", len(df))

        self.processed_df = df
        return self

    def get_splits(
        self,
        test_size: float = 0.2,
        random_state: int = 42,
    ) -> Tuple[pd.DataFrame, pd.DataFrame, pd.Series, pd.Series]:
        """
        Chronological train/test split with feature scaling.

        The scaler is fit only on the training set and saved to disk.

        Returns
        -------
        X_train, X_test, y_train, y_test
        """
        if self.processed_df is None:
            raise RuntimeError("Call preprocess() first.")

        df = self.processed_df
        X = df[FEATURE_COLS].copy()
        y = df[TARGET_COL].copy()

        # Chronological split
        split_idx = int(len(df) * (1 - test_size))
        X_train, X_test = X.iloc[:split_idx], X.iloc[split_idx:]
        y_train, y_test = y.iloc[:split_idx], y.iloc[split_idx:]

        # Scale — fill any residual NaN with 0 (scaled mean) for full compatibility
        X_train_scaled = pd.DataFrame(
            self.scaler.fit_transform(X_train),
            columns=FEATURE_COLS,
        ).fillna(0.0)
        X_test_scaled = pd.DataFrame(
            self.scaler.transform(X_test),
            columns=FEATURE_COLS,
        ).fillna(0.0)
        self._scaler_fitted = True

        logger.info(
            "Train: %d rows | Test: %d rows", len(X_train_scaled), len(X_test_scaled)
        )
        return X_train_scaled, X_test_scaled, y_train.reset_index(drop=True), y_test.reset_index(drop=True)

    def save_scaler(self) -> Path:
        """Persist the fitted StandardScaler to models/scaler.pkl."""
        if not self._scaler_fitted:
            raise RuntimeError("Scaler not fitted yet. Call get_splits() first.")
        out = PATHS["scaler"]
        joblib.dump(self.scaler, out)
        logger.info("Scaler saved → %s", out)
        return out

    def load_scaler(self) -> StandardScaler:
        """Load a previously saved scaler from disk."""
        self.scaler = joblib.load(PATHS["scaler"])
        self._scaler_fitted = True
        return self.scaler

    def get_zone_aqi_map(self) -> Dict[str, float]:
        """
        Return average AQI per zone from the processed dataset.
        Used as a fallback when live prediction is not available.
        """
        if self.processed_df is None:
            raise RuntimeError("Call preprocess() first.")
        return (
            self.processed_df.groupby("Zone")["AQI"]
            .mean()
            .round(2)
            .to_dict()
        )

    def get_station_summary(self) -> pd.DataFrame:
        """Return per-zone descriptive statistics for AQI."""
        if self.processed_df is None:
            raise RuntimeError("Call preprocess() first.")
        return (
            self.processed_df.groupby("Zone")["AQI"]
            .describe()
            .round(2)
        )
