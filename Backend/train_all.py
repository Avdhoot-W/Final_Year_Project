"""
train_all.py — One-command training orchestrator.

Runs the full training pipeline:
  1. Load and preprocess Pune IITM station data
  2. Train RandomForest + LinearRegression; select best by RMSE
  3. Generate SHAP summary plot
  4. Train Q-learning RL agent for 1000 episodes
  5. Generate reward convergence plot
  6. Print evaluation metrics summary

Usage
-----
    python train_all.py [--episodes N] [--rf-trees N]
"""

from __future__ import annotations

import argparse
import json
import logging
import sys
import time
from pathlib import Path

import numpy as np

try:
    from .utils import PATHS, setup_logging, ensure_dirs
except ImportError:
    from utils import PATHS, setup_logging, ensure_dirs

logger = logging.getLogger("aqi_system.train_all")


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Train all AQI system models.")
    parser.add_argument("--episodes",  type=int, default=1000, help="RL training episodes (default: 1000)")
    parser.add_argument("--rf-trees",  type=int, default=200,  help="RF n_estimators (default: 200)")
    parser.add_argument("--test-size", type=float, default=0.2, help="Test split fraction (default: 0.2)")
    return parser.parse_args()


def train_prediction_model(args: argparse.Namespace) -> dict:
    """Train, evaluate, and save the AQI prediction model. Returns metrics dict."""
    try:
        from .data_pipeline import DataPipeline
        from .prediction_model import AQIPredictor
    except ImportError:
        from data_pipeline import DataPipeline
        from prediction_model import AQIPredictor

    logger.info("=" * 60)
    logger.info("STEP 1 -- Data Pipeline")
    logger.info("=" * 60)
    pipeline = DataPipeline()
    pipeline.load_data()
    pipeline.preprocess()
    X_train, X_test, y_train, y_test = pipeline.get_splits(test_size=args.test_size)
    pipeline.save_scaler()

    zone_aqi = pipeline.get_zone_aqi_map()
    logger.info("Zone average AQI: %s", zone_aqi)

    # ── Save per-zone hourly AQI stats for routing ─────────────────────────
    try:
        df = pipeline.processed_df
        zone_stats: dict = {}
        for zone in ["Alandi", "Bhosari", "Hadapsar"]:
            zone_df = df[df["Zone"] == zone] if "Zone" in df.columns else df[df["Station"].str.contains(zone, case=False, na=False)]
            if zone_df.empty:
                zone_stats[zone] = {str(h): round(zone_aqi.get(zone, 150.0), 2) for h in range(24)}
            else:
                hourly = zone_df.groupby("Hour")["AQI"].mean()
                zone_stats[zone] = {}
                for h in range(24):
                    zone_stats[zone][str(h)] = round(float(hourly.get(h, zone_aqi.get(zone, 150.0))), 2)
        # Central = average of all zones
        zone_stats["Central"] = {
            str(h): round(float(np.mean([zone_stats[z][str(h)] for z in ["Alandi", "Bhosari", "Hadapsar"]])), 2)
            for h in range(24)
        }
        with open(PATHS["zone_stats"], "w", encoding="utf-8") as f:
            json.dump(zone_stats, f, indent=2)
        logger.info("Zone stats saved -> %s", PATHS["zone_stats"])
    except Exception as e:
        logger.warning("Failed to save zone stats (non-critical): %s", e)

    logger.info("=" * 60)
    logger.info("STEP 2 -- ML Model Training")
    logger.info("=" * 60)
    predictor = AQIPredictor(n_estimators=args.rf_trees)
    predictor.train(X_train, y_train)
    metrics = predictor.compare_models(X_test, y_test)
    predictor.save()

    logger.info("=" * 60)
    logger.info("STEP 3 -- SHAP Explainability")
    logger.info("=" * 60)
    try:
        from .explainability import PredictionExplainer
    except ImportError:
        from explainability import PredictionExplainer
    import pandas as pd

    bg_size = min(200, len(X_train))
    X_background = X_train.sample(bg_size, random_state=42)
    X_sample     = X_test.sample(min(500, len(X_test)), random_state=42)

    explainer = PredictionExplainer(
        model=predictor.best_model,
        feature_names=predictor.feature_names,
        X_background=X_background,
    )
    try:
        explainer.plot_shap_summary(X_sample, max_display=13)
        logger.info("SHAP summary plot saved.")
    except Exception as e:
        logger.warning("SHAP plot failed (non-critical): %s", e)

    return metrics


def train_rl_agent(episodes: int) -> dict:
    """Train and save the RL advisory agent. Returns stats dict."""
    try:
        from .rl_agent import QLearningAgent
        from .explainability import RLExplainer
    except ImportError:
        from rl_agent import QLearningAgent
        from explainability import RLExplainer

    logger.info("=" * 60)
    logger.info("STEP 4 — RL Agent Training (%d episodes)", episodes)
    logger.info("=" * 60)
    agent = QLearningAgent(alpha=0.1, gamma=0.9, epsilon=1.0, epsilon_decay=0.002)
    reward_history = agent.train(episodes=episodes, steps_per_episode=50)
    agent.save()

    logger.info("=" * 60)
    logger.info("STEP 5 — Reward Convergence Plot")
    logger.info("=" * 60)
    RLExplainer.plot_reward_curve(reward_history)

    cumulative = agent.get_cumulative_reward()
    avg_last   = float(np.mean(reward_history[-100:]))

    return {
        "cumulative_reward": round(cumulative, 2),
        "avg_reward_last100": round(avg_last, 2),
        "total_episodes": episodes,
    }


def print_summary(ml_metrics: dict, rl_stats: dict) -> None:
    """Pretty-print evaluation metrics."""
    sep = "=" * 60
    print(f"\n{sep}")
    print("  AQI SYSTEM -- TRAINING COMPLETE")
    print(sep)
    print("\n[ML] PREDICTION MODEL METRICS")
    for model_name, m in ml_metrics.items():
        print(f"  {model_name:20s} -> MAE={m['MAE']:.3f} | RMSE={m['RMSE']:.3f} | R2={m['R2']:.4f}")

    print("\n[RL] RL AGENT METRICS")
    print(f"  Episodes              : {rl_stats['total_episodes']}")
    print(f"  Cumulative Reward     : {rl_stats['cumulative_reward']:.1f}")
    print(f"  Avg Reward (last 100) : {rl_stats['avg_reward_last100']:.2f}")

    print("\n[OK] SAVED ARTEFACTS")
    for key in ("aqi_predictor", "scaler", "rl_agent", "shap_summary", "reward_curve"):
        p = PATHS[key]
        status = "OK" if p.exists() else "MISSING"
        print(f"  [{status}] {p}")
    print(f"\n{sep}\n")


def main() -> None:
    setup_logging()
    ensure_dirs()
    args = parse_args()

    t0 = time.time()
    ml_metrics = train_prediction_model(args)
    rl_stats   = train_rl_agent(args.episodes)
    elapsed    = time.time() - t0

    print_summary(ml_metrics, rl_stats)
    logger.info("Total training time: %.1f seconds", elapsed)


if __name__ == "__main__":
    main()
