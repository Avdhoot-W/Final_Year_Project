"""
evaluate_model.py -- EDA reports, model evaluation plots, and metric summaries.

Generates:
  - EDA: correlation matrix, AQI distribution, pollutant distributions, time trends
  - Model: actual vs predicted, residuals, feature importance, CV score comparison
  - Summary report (text)

All plots saved to ML_Model/reports/
"""

import logging
import warnings
from pathlib import Path
from typing import Optional

import matplotlib
matplotlib.use("Agg")  # non-interactive backend (safe for scripts)
import matplotlib.pyplot as plt
import matplotlib.gridspec as gridspec
import numpy as np
import pandas as pd
import seaborn as sns
from sklearn.metrics import mean_absolute_error, mean_squared_error, r2_score

from config import (
    REPORTS_DIR, TARGET_COL,
    PLOT_CORRELATION, PLOT_AQI_DIST, PLOT_POLLUTANT_DIST,
    PLOT_TIME_TRENDS, PLOT_FEATURE_IMP, PLOT_ACTUAL_PRED,
    PLOT_RESIDUALS, PLOT_CV_SCORES,
)

warnings.filterwarnings("ignore")
log = logging.getLogger(__name__)

# Consistent dark-ish style
plt.rcParams.update({
    "figure.facecolor": "#0f172a",
    "axes.facecolor":   "#1e293b",
    "axes.edgecolor":   "#334155",
    "axes.labelcolor":  "#e2e8f0",
    "xtick.color":      "#94a3b8",
    "ytick.color":      "#94a3b8",
    "text.color":       "#e2e8f0",
    "grid.color":       "#334155",
    "grid.linestyle":   "--",
    "grid.alpha":       0.5,
    "legend.facecolor": "#1e293b",
    "legend.edgecolor": "#334155",
    "figure.dpi":       120,
    "font.size":        10,
})

AQI_PALETTE = ["#22c55e", "#84cc16", "#eab308", "#f97316", "#ef4444", "#7c3aed"]


def _save(fig, name: str):
    path = REPORTS_DIR / name
    fig.savefig(path, bbox_inches="tight", dpi=120, facecolor=fig.get_facecolor())
    plt.close(fig)
    log.info(f"  Plot saved -> {path}")


# -- EDA Plots -----------------------------------------------------------------

def plot_correlation_matrix(df: pd.DataFrame):
    numeric = df.select_dtypes(include=[np.number]).copy()
    # Keep only columns with <50% NaN and drop near-zero variance
    numeric = numeric.dropna(thresh=int(len(numeric) * 0.5), axis=1)
    corr = numeric.corr()

    fig, ax = plt.subplots(figsize=(14, 12))
    mask = np.triu(np.ones_like(corr, dtype=bool))
    cmap = sns.diverging_palette(230, 20, as_cmap=True)
    sns.heatmap(
        corr, mask=mask, cmap=cmap, vmax=1, vmin=-1, center=0,
        square=True, linewidths=0.4, cbar_kws={"shrink": 0.8},
        ax=ax, annot=len(corr) <= 15, fmt=".2f",
        annot_kws={"size": 7},
    )
    ax.set_title("Feature Correlation Matrix", pad=15, fontsize=14, fontweight="bold", color="#818cf8")
    _save(fig, PLOT_CORRELATION)


def plot_aqi_distribution(df: pd.DataFrame):
    if TARGET_COL not in df.columns:
        return
    fig, axes = plt.subplots(1, 2, figsize=(14, 5))

    # Histogram
    axes[0].hist(df[TARGET_COL].dropna(), bins=60, color="#6366f1", alpha=0.8, edgecolor="#4338ca")
    axes[0].set_xlabel("AQI", fontweight="bold")
    axes[0].set_ylabel("Count", fontweight="bold")
    axes[0].set_title("AQI Distribution", fontweight="bold", color="#818cf8")

    # Box plot by zone
    if "Zone" in df.columns:
        zones = df["Zone"].unique()
        data_by_zone = [df[df["Zone"] == z][TARGET_COL].dropna() for z in zones]
        bp = axes[1].boxplot(data_by_zone, labels=zones, patch_artist=True, notch=False)
        for patch, color in zip(bp["boxes"], AQI_PALETTE):
            patch.set_facecolor(color)
            patch.set_alpha(0.7)
        axes[1].set_ylabel("AQI", fontweight="bold")
        axes[1].set_title("AQI by Zone", fontweight="bold", color="#818cf8")
    else:
        axes[1].set_visible(False)

    # Add AQI category bands
    for lo, hi, label, color in [
        (0, 50, "Good", "#22c55e"), (50, 100, "Satisfactory", "#84cc16"),
        (100, 200, "Moderate", "#eab308"), (200, 300, "Poor", "#f97316"),
        (300, 400, "Very Poor", "#ef4444"), (400, 500, "Severe", "#7c3aed"),
    ]:
        axes[0].axvspan(lo, hi, alpha=0.06, color=color, label=label)
    axes[0].legend(fontsize=7, loc="upper right")

    fig.suptitle("AQI Analysis -- Pune IITM 2024-25", fontsize=13, fontweight="bold", color="#818cf8")
    _save(fig, PLOT_AQI_DIST)


def plot_pollutant_distributions(df: pd.DataFrame):
    pollutant_cols = [c for c in ["PM25", "PM10", "NO2", "CO", "Ozone", "NO", "NOx", "Benzene"]
                      if c in df.columns and df[c].notna().sum() > 100]
    if not pollutant_cols:
        return

    n = len(pollutant_cols)
    ncols = 4
    nrows = (n + ncols - 1) // ncols
    fig, axes = plt.subplots(nrows, ncols, figsize=(16, 4.5 * nrows))
    axes = axes.flatten()

    for i, col in enumerate(pollutant_cols):
        axes[i].hist(df[col].dropna(), bins=40, color=AQI_PALETTE[i % len(AQI_PALETTE)], alpha=0.8, edgecolor="none")
        axes[i].set_title(col, fontweight="bold", color="#e2e8f0", fontsize=11)
        axes[i].set_xlabel("µg/m³", fontsize=9)
        axes[i].axvline(df[col].median(), color="#f59e0b", linestyle="--", linewidth=1.5, label=f"Median={df[col].median():.1f}")
        axes[i].legend(fontsize=8)

    for j in range(i + 1, len(axes)):
        axes[j].set_visible(False)

    fig.suptitle("Pollutant Concentration Distributions", fontsize=13, fontweight="bold", color="#818cf8")
    plt.tight_layout(rect=[0, 0, 1, 0.96])
    _save(fig, PLOT_POLLUTANT_DIST)


def plot_time_trends(df: pd.DataFrame):
    if TARGET_COL not in df.columns:
        return

    fig, axes = plt.subplots(1, 2, figsize=(14, 5))

    # Hourly AQI mean
    if "Hour" in df.columns:
        hourly = df.groupby("Hour")[TARGET_COL].mean()
        axes[0].plot(hourly.index, hourly.values, color="#818cf8", linewidth=2.5, marker="o", markersize=5)
        axes[0].fill_between(hourly.index, hourly.values, alpha=0.2, color="#6366f1")
        axes[0].set_xlabel("Hour of Day", fontweight="bold")
        axes[0].set_ylabel("Mean AQI", fontweight="bold")
        axes[0].set_title("Hourly AQI Pattern (All Zones)", fontweight="bold", color="#818cf8")
        axes[0].set_xticks(range(0, 24, 2))

    # Monthly AQI mean
    if "Month" in df.columns:
        month_names = ["Jan","Feb","Mar","Apr","May","Jun","Jul","Aug","Sep","Oct","Nov","Dec"]
        monthly = df.groupby("Month")[TARGET_COL].mean()
        colors = [AQI_PALETTE[i % len(AQI_PALETTE)] for i in range(len(monthly))]
        axes[1].bar(
            [month_names[m - 1] for m in monthly.index],
            monthly.values, color=colors, alpha=0.85
        )
        axes[1].set_xlabel("Month", fontweight="bold")
        axes[1].set_ylabel("Mean AQI", fontweight="bold")
        axes[1].set_title("Monthly AQI Pattern", fontweight="bold", color="#818cf8")
        axes[1].tick_params(axis="x", rotation=30)

    fig.suptitle("AQI Time Trends -- Pune 2024-25", fontsize=13, fontweight="bold", color="#818cf8")
    plt.tight_layout(rect=[0, 0, 1, 0.95])
    _save(fig, PLOT_TIME_TRENDS)


def run_eda(df: pd.DataFrame):
    """Generate all EDA plots."""
    log.info("-- Generating EDA Plots --")
    plot_correlation_matrix(df)
    plot_aqi_distribution(df)
    plot_pollutant_distributions(df)
    plot_time_trends(df)


# -- Model Evaluation Plots ----------------------------------------------------

def plot_actual_vs_predicted(y_true: np.ndarray, y_pred: np.ndarray, model_name: str, split: str = "Test"):
    fig, axes = plt.subplots(1, 2, figsize=(14, 6))

    # Scatter
    lim = (min(y_true.min(), y_pred.min()) - 5, max(y_true.max(), y_pred.max()) + 5)
    axes[0].scatter(y_true, y_pred, alpha=0.25, s=12, color="#6366f1", edgecolors="none")
    axes[0].plot(lim, lim, color="#ef4444", linewidth=2, linestyle="--", label="Perfect fit")
    axes[0].set_xlabel("Actual AQI", fontweight="bold")
    axes[0].set_ylabel("Predicted AQI", fontweight="bold")
    axes[0].set_title(f"Actual vs Predicted -- {model_name} ({split})", fontweight="bold", color="#818cf8")
    axes[0].legend()

    mae  = mean_absolute_error(y_true, y_pred)
    rmse = float(np.sqrt(mean_squared_error(y_true, y_pred)))
    r2   = r2_score(y_true, y_pred)
    axes[0].text(0.05, 0.95, f"MAE={mae:.2f}  RMSE={rmse:.2f}  R2={r2:.4f}",
                 transform=axes[0].transAxes, verticalalignment="top",
                 fontsize=9, color="#a78bfa",
                 bbox=dict(facecolor="#1e293b", edgecolor="#6366f1", alpha=0.85))

    # Density histogram
    axes[1].hist(y_true, bins=50, alpha=0.7, label="Actual", color="#22c55e")
    axes[1].hist(y_pred, bins=50, alpha=0.7, label="Predicted", color="#f97316")
    axes[1].set_xlabel("AQI", fontweight="bold")
    axes[1].set_ylabel("Count", fontweight="bold")
    axes[1].set_title("AQI Distribution Comparison", fontweight="bold", color="#818cf8")
    axes[1].legend()

    _save(fig, PLOT_ACTUAL_PRED)


def plot_residuals(y_true: np.ndarray, y_pred: np.ndarray, model_name: str):
    residuals = y_true - y_pred

    fig, axes = plt.subplots(1, 2, figsize=(14, 5))

    # Residual vs predicted
    axes[0].scatter(y_pred, residuals, alpha=0.25, s=12, color="#818cf8", edgecolors="none")
    axes[0].axhline(0, color="#ef4444", linewidth=2, linestyle="--")
    axes[0].set_xlabel("Predicted AQI", fontweight="bold")
    axes[0].set_ylabel("Residuals (Actual ? Predicted)", fontweight="bold")
    axes[0].set_title(f"Residuals vs Predicted -- {model_name}", fontweight="bold", color="#818cf8")

    # Residual distribution
    axes[1].hist(residuals, bins=60, color="#6366f1", edgecolor="none", alpha=0.85)
    axes[1].axvline(0, color="#ef4444", linewidth=2, linestyle="--")
    axes[1].axvline(residuals.mean(), color="#f97316", linewidth=1.5, linestyle=":", label=f"Mean={residuals.mean():.2f}")
    axes[1].set_xlabel("Residual", fontweight="bold")
    axes[1].set_ylabel("Count", fontweight="bold")
    axes[1].set_title("Residual Distribution", fontweight="bold", color="#818cf8")
    axes[1].legend()

    _save(fig, PLOT_RESIDUALS)


def plot_feature_importance(model, feature_cols: list, top_n: int = 20):
    """Plot feature importance (RF / XGB) or coefficients (LR)."""
    if hasattr(model, "feature_importances_"):
        importances = model.feature_importances_
        kind = "Importance"
    elif hasattr(model, "coef_"):
        importances = np.abs(model.coef_)
        kind = "|Coefficient|"
    else:
        log.warning("Model has no feature_importances_ or coef_; skipping plot")
        return

    importance_df = pd.DataFrame({"Feature": feature_cols, "Importance": importances})
    importance_df = importance_df.sort_values("Importance", ascending=True).tail(top_n)

    fig, ax = plt.subplots(figsize=(10, max(6, top_n * 0.35)))
    colors = [AQI_PALETTE[int(i * len(AQI_PALETTE) / len(importance_df))]
              for i in range(len(importance_df))]
    ax.barh(importance_df["Feature"], importance_df["Importance"], color=colors, alpha=0.85)
    ax.set_xlabel(kind, fontweight="bold")
    ax.set_title(f"Top {top_n} Feature Importance", fontweight="bold", color="#818cf8", fontsize=13)

    _save(fig, PLOT_FEATURE_IMP)


def plot_cv_scores(all_metrics: dict):
    """Bar chart comparing CV RMSE across all trained models."""
    names = list(all_metrics.keys())
    cv_rmse = [m.get("cv", {}).get("cv_rmse_mean", 0) for m in all_metrics.values()]
    cv_std  = [m.get("cv", {}).get("cv_rmse_std", 0)  for m in all_metrics.values()]

    fig, ax = plt.subplots(figsize=(8, 5))
    bars = ax.bar(names, cv_rmse, yerr=cv_std, capsize=6,
                   color=AQI_PALETTE[:len(names)], alpha=0.85, edgecolor="none")
    ax.set_ylabel("CV RMSE (5-fold)", fontweight="bold")
    ax.set_title("Cross-Validation RMSE Comparison", fontweight="bold", color="#818cf8", fontsize=13)

    for bar, v in zip(bars, cv_rmse):
        ax.text(bar.get_x() + bar.get_width() / 2, bar.get_height() + 0.5,
                f"{v:.2f}", ha="center", va="bottom", fontsize=10, color="#e2e8f0")

    _save(fig, PLOT_CV_SCORES)


# -- Summary Report ------------------------------------------------------------

def generate_summary_report(
    df_clean: pd.DataFrame,
    all_metrics: dict,
    best_model_name: str,
    feature_cols: list,
    output_path: Optional[Path] = None,
) -> str:
    if output_path is None:
        output_path = REPORTS_DIR / "summary_report.txt"

    lines = [
        "=" * 70,
        "     AQI FORECASTING SYSTEM -- ML PIPELINE SUMMARY REPORT",
        "=" * 70,
        "",
        "-- DATASET ---------------------------------------------------------",
        f"  Source:            Pune IITM 2024-25 (Alandi, Bhosari, Hadapsar)",
        f"  Total rows:        {len(df_clean):,}",
        f"  Total columns:     {df_clean.shape[1]}",
        f"  Target:            AQI (computed via CPCB sub-index method)",
    ]

    if TARGET_COL in df_clean.columns:
        aqi = df_clean[TARGET_COL]
        lines += [
            f"  AQI range:         {aqi.min():.1f} – {aqi.max():.1f}",
            f"  AQI mean:          {aqi.mean():.1f}",
            f"  AQI median:        {aqi.median():.1f}",
        ]

    lines += [
        "",
        "-- WHAT WAS REMOVED ------------------------------------------------",
        "  - Columns with >50% missing values (NH3, AT, RH, WS, WD, RF, TOT-RF,",
        "    SR, BP, VWS -- entire station meteorological sensor absent)",
        "  - Rows where fewer than 3 CPCB pollutant sub-indices could be computed",
        "  - Duplicate records (same timestamp + zone)",
        "  - Outliers capped using IQR winsorization (k=2.0), not removed",
        "",
        "-- WHAT WAS ENGINEERED ---------------------------------------------",
        "  - Hour/DayOfWeek/Month/Season extracted from Timestamp",
        "  - Cyclical encoding: Hour_sin/cos, DayOfWeek_sin/cos, Month_sin/cos",
        "  - Traffic proxy (hourly weight, 0–1, based on Indian urban pattern)",
        "  - PM25/PM10 ratio, NO/NO2 ratio, CO/Ozone ratio",
        "  - AQI_Lag1 (previous hour AQI), AQI_Roll3 (3h rolling mean),",
        "    AQI_Roll6 (6h rolling mean) -- computed per-zone, no leakage",
        "  - Zone ordinal encoding (Alandi=0, Bhosari=1, Hadapsar=2)",
        f"  Total features used: {len(feature_cols)}",
        f"  Features: {feature_cols}",
        "",
        "-- MODEL TRAINING ---------------------------------------------------",
        f"  Split: 70% train / 15% val / 15% test (chronological)",
        f"  Cross-validation: {5}-fold (no shuffle -- time-aware)",
        "  Models: Linear Regression (baseline), Random Forest (GridSearchCV)",
        "          XGBoost (conditional -- if RF R2 < 0.90)",
        "",
        "-- EVALUATION METRICS ---------------------------------------------",
    ]

    for name, m in all_metrics.items():
        marker = " <- SELECTED" if name == best_model_name else ""
        lines.append(f"\n  {name}{marker}")
        for split in ("val", "test"):
            s = m.get(split, {})
            lines.append(f"    {split.upper():5s} -> MAE={s.get('MAE',0):.3f}  RMSE={s.get('RMSE',0):.3f}  R2={s.get('R2',0):.4f}")
        cv = m.get("cv", {})
        if cv:
            lines.append(f"    CV    -> RMSE={cv.get('cv_rmse_mean',0):.3f} +/- {cv.get('cv_rmse_std',0):.3f}  R2={cv.get('cv_r2_mean',0):.4f}")

    lines += [
        "",
        "-- MODEL SELECTION REASONING --------------------------------------",
        f"  Best model: {best_model_name}",
        "  Selection criteria: Lowest validation RMSE + Highest validation R2",
        "  Stability check: gap between CV RMSE and Val RMSE assessed",
        "  Random Forest preferred: ensemble robustness, OOB error estimate,",
        "    no need for strict feature scale assumptions vs Linear Regression",
        "",
        "-- OUTPUT FILES ---------------------------------------------------",
        "  ML_Model/models/aqi_predictor.pkl     -- trained model",
        "  ML_Model/models/scaler.pkl            -- StandardScaler",
        "  ML_Model/models/feature_list.pkl      -- ordered feature list",
        "  ML_Model/models/metrics.json          -- all metric results",
        "  ML_Model/models/training_metadata.json",
        "  ML_Model/models/cleaned_dataset.csv",
        "  ML_Model/reports/correlation_matrix.png",
        "  ML_Model/reports/aqi_distribution.png",
        "  ML_Model/reports/pollutant_distributions.png",
        "  ML_Model/reports/hourly_daily_trends.png",
        "  ML_Model/reports/feature_importance.png",
        "  ML_Model/reports/actual_vs_predicted.png",
        "  ML_Model/reports/residuals.png",
        "  ML_Model/reports/cross_validation_scores.png",
        "",
        "-- FASTAPI INTEGRATION ---------------------------------------------",
        "  Load model:    joblib.load('ML_Model/models/aqi_predictor.pkl')",
        "  Load scaler:   joblib.load('ML_Model/models/scaler.pkl')",
        "  Feature order: joblib.load('ML_Model/models/feature_list.pkl')",
        "",
        "=" * 70,
    ]

    report = "\n".join(lines)
    with open(output_path, "w") as f:
        f.write(report)
    log.info(f"Summary report saved -> {output_path}")
    return report


def run_evaluation(
    best_model,
    best_model_name: str,
    all_metrics: dict,
    X_train: np.ndarray, y_train: np.ndarray,
    X_val: np.ndarray,   y_val: np.ndarray,
    X_test: np.ndarray,  y_test: np.ndarray,
    feature_cols: list,
    df_clean: pd.DataFrame,
):
    """Full evaluation pipeline: EDA + model plots + summary report."""
    log.info("======= EVALUATION & REPORTS =======")

    # EDA
    run_eda(df_clean)

    # Model plots on TEST set
    y_pred_test  = best_model.predict(X_test)
    y_pred_train = best_model.predict(X_train)

    log.info("-- Model evaluation plots --")
    plot_actual_vs_predicted(y_test, y_pred_test, best_model_name, "Test")
    plot_residuals(y_test, y_pred_test, best_model_name)
    plot_feature_importance(best_model, feature_cols)
    plot_cv_scores(all_metrics)

    # Summary report
    report = generate_summary_report(
        df_clean, all_metrics, best_model_name, feature_cols
    )
    print("\n" + report)
    log.info("All evaluation complete.")
