"""
utils.py — Shared utilities for the AQI Decision System.

Provides:
  - Centralised path management (no hardcoded paths elsewhere)
  - Python logging setup
  - CPCB AQI sub-index computation
  - AQI category helpers
  - Action / category label maps
  - Discretisation helper for RL states
"""

from __future__ import annotations

import logging
import os
from pathlib import Path
from typing import Dict, List, Optional

import numpy as np

# ---------------------------------------------------------------------------
# Paths (single source of truth)
# ---------------------------------------------------------------------------

# Resolve backend root relative to this file so the project is portable
_BACKEND_ROOT: Path = Path(__file__).resolve().parent

PATHS: Dict[str, Path] = {
    "backend_root": _BACKEND_ROOT,
    "data_dir": _BACKEND_ROOT / "data",
    "models_dir": _BACKEND_ROOT / "models",
    # Raw station CSVs
    "alandi_csv":   _BACKEND_ROOT / "data" / "pune-alandi-iitm-2024-25.csv",
    "bhosari_csv":  _BACKEND_ROOT / "data" / "pune-bhosari-iitm-2024-25.csv",
    "hadapsar_csv": _BACKEND_ROOT / "data" / "pune-hadapsar-iitm-2024-25.csv",
    # Saved artefacts
    "aqi_predictor": _BACKEND_ROOT / "models" / "aqi_predictor.pkl",
    "scaler":        _BACKEND_ROOT / "models" / "scaler.pkl",
    "rl_agent":      _BACKEND_ROOT / "models" / "rl_agent.pkl",
    "shap_summary":  _BACKEND_ROOT / "models" / "shap_summary.png",
    "reward_curve":  _BACKEND_ROOT / "models" / "reward_curve.png",
    "zone_stats":    _BACKEND_ROOT / "models" / "zone_stats.json",
    "graph_config":  _BACKEND_ROOT / "graph_config.json",
    "metrics_cache": _BACKEND_ROOT / "models" / "metrics.json",
}


def ensure_dirs() -> None:
    """Create models/ and data/ directories if they don't exist."""
    for key in ("data_dir", "models_dir"):
        PATHS[key].mkdir(parents=True, exist_ok=True)


# ---------------------------------------------------------------------------
# Logging
# ---------------------------------------------------------------------------

def setup_logging(level: int = logging.INFO) -> logging.Logger:
    """
    Configure the root logger with both console and file handlers.

    Returns
    -------
    logging.Logger
        The configured root logger.
    """
    ensure_dirs()
    log_file = PATHS["backend_root"] / "aqi_system.log"

    logging.basicConfig(
        level=level,
        format="%(asctime)s | %(levelname)-8s | %(name)s | %(message)s",
        datefmt="%Y-%m-%d %H:%M:%S",
        handlers=[
            logging.StreamHandler(),
            logging.FileHandler(log_file, encoding="utf-8"),
        ],
    )
    return logging.getLogger("aqi_system")


# ---------------------------------------------------------------------------
# Labels & Categories
# ---------------------------------------------------------------------------

ACTION_LABELS: Dict[int, str] = {
    0: "No Alert",
    1: "Mild Advisory",
    2: "Strong Warning",
    3: "Suggest Alternative Route",
}

AQI_CATEGORIES: Dict[str, tuple] = {
    "Good":       (0,   50),
    "Satisfactory": (51, 100),
    "Moderate":   (101, 200),
    "Poor":       (201, 300),
    "Very Poor":  (301, 400),
    "Severe":     (401, 500),
}

ZONE_STATIONS: Dict[str, str] = {
    "Alandi":   "Alandi, Pune - IITM",
    "Bhosari":  "Bhosari, Pune - IITM",
    "Hadapsar": "Hadapsar, Pune - IITM",
}


def aqi_to_category(aqi: float) -> str:
    """
    Map a numeric AQI value to its CPCB category string.

    Parameters
    ----------
    aqi : float
        AQI value (0–500+).

    Returns
    -------
    str
        Category name, e.g. ``"Moderate"``.
    """
    for category, (lo, hi) in AQI_CATEGORIES.items():
        if lo <= aqi <= hi:
            return category
    return "Severe" if aqi > 400 else "Good"


def aqi_to_state_index(aqi: float) -> int:
    """
    Discretise AQI into one of 5 RL state indices.

    States
    ------
    0 → 0–100   (Good / Satisfactory)
    1 → 101–200 (Moderate)
    2 → 201–300 (Poor)
    3 → 301–400 (Very Poor)
    4 → 401+    (Severe)
    """
    if aqi <= 100:
        return 0
    elif aqi <= 200:
        return 1
    elif aqi <= 300:
        return 2
    elif aqi <= 400:
        return 3
    return 4


# ---------------------------------------------------------------------------
# CPCB AQI Sub-index Computation
# ---------------------------------------------------------------------------

# Breakpoints: (conc_lo, conc_hi, index_lo, index_hi)
_PM25_BREAKPOINTS = [
    (0,    30,   0,   50),
    (31,   60,   51,  100),
    (61,   90,   101, 200),
    (91,   120,  201, 300),
    (121,  250,  301, 400),
    (251,  380,  401, 500),
]

_PM10_BREAKPOINTS = [
    (0,    50,   0,   50),
    (51,   100,  51,  100),
    (101,  250,  101, 200),
    (251,  350,  201, 300),
    (351,  430,  301, 400),
    (431,  600,  401, 500),
]

_NO2_BREAKPOINTS = [
    (0,    40,   0,   50),
    (41,   80,   51,  100),
    (81,   180,  101, 200),
    (181,  280,  201, 300),
    (281,  400,  301, 400),
    (401,  490,  401, 500),
]

_SO2_BREAKPOINTS = [
    (0,    40,   0,   50),
    (41,   80,   51,  100),
    (81,   380,  101, 200),
    (381,  800,  201, 300),
    (801,  1600, 301, 400),
    (1601, 2100, 401, 500),
]

_CO_BREAKPOINTS = [    # mg/m³
    (0,    1.0,  0,   50),
    (1.1,  2.0,  51,  100),
    (2.1,  10.0, 101, 200),
    (10.1, 17.0, 201, 300),
    (17.1, 34.0, 301, 400),
    (34.1, 46.0, 401, 500),
]

_O3_BREAKPOINTS = [
    (0,    50,   0,   50),
    (51,   100,  51,  100),
    (101,  168,  101, 200),
    (169,  208,  201, 300),
    (209,  748,  301, 400),
    (749,  968,  401, 500),
]


def _sub_index(concentration: float, breakpoints: list) -> Optional[float]:
    """
    Compute CPCB sub-index for a single pollutant using linear interpolation.

    Returns ``None`` if concentration is NaN / negative (missing data).
    """
    if concentration is None or np.isnan(concentration) or concentration < 0:
        return None
    for bp_lo, bp_hi, idx_lo, idx_hi in breakpoints:
        if bp_lo <= concentration <= bp_hi:
            return ((idx_hi - idx_lo) / (bp_hi - bp_lo)) * (concentration - bp_lo) + idx_lo
    # Clamp to maximum category if above all breakpoints
    return 500.0


def compute_aqi_cpcb(
    pm25: float = np.nan,
    pm10: float = np.nan,
    no2: float = np.nan,
    so2: float = np.nan,
    co: float = np.nan,
    o3: float = np.nan,
) -> float:
    """
    Compute India CPCB AQI as the maximum of available sub-indices.

    Parameters
    ----------
    pm25, pm10, no2, so2, co, o3 : float
        Pollutant concentrations (µg/m³ except CO in mg/m³).
        Pass ``np.nan`` for missing measurements.

    Returns
    -------
    float
        Composite AQI (0–500). Returns ``np.nan`` if all inputs are NaN.
    """
    sub_indices: List[float] = []

    pairs = [
        (pm25, _PM25_BREAKPOINTS),
        (pm10, _PM10_BREAKPOINTS),
        (no2,  _NO2_BREAKPOINTS),
        (so2,  _SO2_BREAKPOINTS),
        (co,   _CO_BREAKPOINTS),
        (o3,   _O3_BREAKPOINTS),
    ]
    for conc, bps in pairs:
        si = _sub_index(conc, bps)
        if si is not None:
            sub_indices.append(si)

    return float(max(sub_indices)) if sub_indices else np.nan


# ---------------------------------------------------------------------------
# Discretisation helper
# ---------------------------------------------------------------------------

def discretize(value: float, bins: List[float]) -> int:
    """
    Bin a continuous value into a discrete integer index.

    Parameters
    ----------
    value : float
        The value to bin.
    bins : list of float
        Upper boundaries of each bin (exclusive for the last).

    Returns
    -------
    int
        Zero-based bin index.

    Examples
    --------
    >>> discretize(75, [50, 100, 200, 300])
    1   # falls in (50, 100]
    """
    for i, boundary in enumerate(bins):
        if value <= boundary:
            return i
    return len(bins)
