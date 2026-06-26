"""
explainability.py — SHAP, RL Q-value, and route comparison explainability.

Three explainers
----------------
PredictionExplainer  : SHAP TreeExplainer for the RF prediction model
RLExplainer          : Q-value inspection + natural-language reasoning
RouteExplainer       : AQI exposure comparison between the two routes
"""

from __future__ import annotations

import logging
from pathlib import Path
from typing import Any, Dict, List, Optional

import matplotlib
matplotlib.use("Agg")   # non-interactive backend for server use
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

try:
    from .utils import PATHS, ACTION_LABELS, aqi_to_category, setup_logging
except ImportError:
    from utils import PATHS, ACTION_LABELS, aqi_to_category, setup_logging

logger = logging.getLogger("aqi_system.explainability")


# ---------------------------------------------------------------------------
# 1. Prediction Explainer
# ---------------------------------------------------------------------------

class PredictionExplainer:
    """
    SHAP-based explainability for the AQI prediction model.

    Works with RandomForestRegressor (TreeExplainer) and falls back to
    a KernelExplainer for linear models.
    """

    def __init__(
        self,
        model: Any,
        feature_names: List[str],
        X_background: pd.DataFrame,
    ) -> None:
        """
        Parameters
        ----------
        model         : sklearn estimator (best model from AQIPredictor)
        feature_names : list of str
        X_background  : pd.DataFrame  Background dataset for SHAP baseline
                        (use a sample of train set, ~200 rows)
        """
        self.model         = model
        self.feature_names = feature_names
        self.X_background  = X_background
        self._explainer    = None
        self._init_explainer()

    def _init_explainer(self) -> None:
        """Initialise the appropriate SHAP explainer."""
        try:
            import shap
            from sklearn.ensemble import RandomForestRegressor
            if isinstance(self.model, RandomForestRegressor):
                self._explainer = shap.TreeExplainer(self.model)
                logger.info("SHAP TreeExplainer initialised.")
            else:
                # Fallback: linear explainer for LinearRegression
                self._explainer = shap.LinearExplainer(
                    self.model,
                    self.X_background,
                    feature_perturbation="interventional",
                )
                logger.info("SHAP LinearExplainer initialised.")
        except Exception as e:
            logger.error("SHAP init failed: %s", e)

    def get_shap_values(self, X_instance: pd.DataFrame) -> Optional[np.ndarray]:
        """
        Compute SHAP values for one or more instances.

        Parameters
        ----------
        X_instance : pd.DataFrame  Shape (n, n_features)

        Returns
        -------
        np.ndarray of shape (n, n_features) or None on error.
        """
        if self._explainer is None:
            return None
        try:
            import shap
            sv = self._explainer.shap_values(X_instance)
            # TreeExplainer may return a list for classifiers; take first element
            return sv[0] if isinstance(sv, list) else sv
        except Exception as e:
            logger.error("SHAP value computation failed: %s", e)
            return None

    def get_feature_contributions(
        self, X_instance: pd.DataFrame
    ) -> Dict[str, float]:
        """
        Return per-feature SHAP contributions for a single instance.

        Returns
        -------
        dict  ``{feature_name: shap_value}`` sorted by |shap_value| desc
        """
        sv = self.get_shap_values(X_instance)
        if sv is None:
            return {}
        # Single-row case
        values = sv[0] if sv.ndim > 1 else sv
        contributions = {f: round(float(v), 4) for f, v in zip(self.feature_names, values)}
        return dict(sorted(contributions.items(), key=lambda x: abs(x[1]), reverse=True))

    def plot_shap_summary(
        self,
        X_sample: pd.DataFrame,
        max_display: int = 10,
        save_path: Optional[Path] = None,
    ) -> Path:
        """
        Generate and save a SHAP summary (bee-swarm) plot.

        Parameters
        ----------
        X_sample    : pd.DataFrame  Sample of test/full dataset
        max_display : int           Number of top features to show
        save_path   : Path, optional  Defaults to models/shap_summary.png

        Returns
        -------
        Path  Path to saved image.
        """
        import shap
        save_path = save_path or PATHS["shap_summary"]

        sv = self.get_shap_values(X_sample)
        if sv is None:
            logger.warning("SHAP values unavailable; skipping plot.")
            return save_path

        fig, ax = plt.subplots(figsize=(10, 6))
        shap.summary_plot(
            sv,
            X_sample,
            feature_names=self.feature_names,
            max_display=max_display,
            show=False,
            plot_type="dot",
        )
        plt.title("SHAP Feature Importance — AQI Prediction", fontsize=13, pad=12)
        plt.tight_layout()
        plt.savefig(save_path, dpi=150, bbox_inches="tight")
        plt.close(fig)
        logger.info("SHAP summary plot saved → %s", save_path)
        return save_path


# ---------------------------------------------------------------------------
# 2. RL Explainer
# ---------------------------------------------------------------------------

class RLExplainer:
    """
    Provides natural-language and numeric explanations for RL advisory decisions.
    """

    @staticmethod
    def explain_action(
        agent: Any,
        aqi: float,
    ) -> Dict[str, Any]:
        """
        Explain the advisory action taken by the Q-learning agent.

        Parameters
        ----------
        agent : QLearningAgent
        aqi   : float  Current / predicted AQI value

        Returns
        -------
        dict with keys: selected_action, action_label, q_values, reasoning,
                        aqi_category
        """
        q_values = agent.get_q_values(aqi)
        best_label = max(q_values, key=q_values.get)
        best_action_idx = [k for k, v in ACTION_LABELS.items() if v == best_label][0]
        runner_up = sorted(q_values.items(), key=lambda x: -x[1])

        # Build reasoning string
        reasoning = (
            f"At AQI={aqi:.1f} ({aqi_to_category(aqi)} category), "
            f"action '{best_label}' was chosen because it has the highest "
            f"Q-value ({q_values[best_label]:.4f}). "
        )
        if len(runner_up) > 1:
            second_label, second_q = runner_up[1]
            reasoning += (
                f"The next best option was '{second_label}' "
                f"(Q={second_q:.4f}, difference={q_values[best_label] - second_q:.4f}). "
            )
        reasoning += (
            "This reflects the agent's learned policy: penalise under-alerting "
            "during high-AQI conditions and over-alerting during low-AQI conditions."
        )

        return {
            "aqi":            round(aqi, 2),
            "aqi_category":   aqi_to_category(aqi),
            "selected_action": best_action_idx,
            "action_label":   best_label,
            "q_values":       q_values,
            "reasoning":      reasoning,
        }

    @staticmethod
    def plot_reward_curve(
        reward_history: List[float],
        save_path: Optional[Path] = None,
        window: int = 20,
    ) -> Path:
        """
        Generate and save the RL reward convergence plot.

        Parameters
        ----------
        reward_history : list of float  Per-episode cumulative reward
        save_path      : Path, optional
        window         : int  Rolling average window size

        Returns
        -------
        Path  Path to saved image.
        """
        save_path = save_path or PATHS["reward_curve"]

        episodes = np.arange(1, len(reward_history) + 1)
        rewards  = np.array(reward_history)

        # Rolling average
        if len(rewards) >= window:
            rolling = pd.Series(rewards).rolling(window).mean().values
        else:
            rolling = rewards.copy()

        fig, ax = plt.subplots(figsize=(10, 5))
        ax.plot(episodes, rewards,  alpha=0.35, color="#5B9BD5", linewidth=0.8, label="Episode Reward")
        ax.plot(episodes, rolling, color="#E64646",  linewidth=2.2, label=f"Rolling Avg ({window} ep)")
        ax.axhline(0, color="gray", linewidth=0.8, linestyle="--", alpha=0.5)
        ax.set_xlabel("Episode", fontsize=12)
        ax.set_ylabel("Cumulative Reward", fontsize=12)
        ax.set_title("RL Agent — Reward Convergence", fontsize=14, fontweight="bold")
        ax.legend(fontsize=11)
        ax.grid(axis="y", alpha=0.3)
        plt.tight_layout()
        plt.savefig(save_path, dpi=150, bbox_inches="tight")
        plt.close(fig)
        logger.info("Reward curve saved → %s", save_path)
        return save_path


# ---------------------------------------------------------------------------
# 3. Route Explainer
# ---------------------------------------------------------------------------

class RouteExplainer:
    """
    Explains why the health (minimum-exposure) route is recommended.
    """

    @staticmethod
    def explain(route_result: Dict[str, Any]) -> Dict[str, Any]:
        """
        Generate a human-readable explanation of the route comparison.

        Parameters
        ----------
        route_result : dict  Output from RoutingEngine.find_routes()

        Returns
        -------
        dict with per-route stats and reasoning text.
        """
        if "error" in route_result:
            return {"explanation": route_result["error"]}

        dr = route_result["distance_route"]
        er = route_result["exposure_route"]
        reduction = route_result["exposure_reduction_pct"]

        explanation = (
            f"The Shortest Distance Route covers {dr['total_km']} km "
            f"in ~{dr['total_time_min']} min with an AQI exposure score of "
            f"{dr['exposure_score']:.1f} (score = Σ avg_AQI × travel_time per segment).\n\n"
            f"The Health Route covers {er['total_km']} km "
            f"in ~{er['total_time_min']} min with an exposure score of "
            f"{er['exposure_score']:.1f}.\n\n"
        )

        aqi_nodes_dr = dr.get("aqi_per_node", {})
        aqi_nodes_er = er.get("aqi_per_node", {})
        max_aqi_dr   = max(aqi_nodes_dr.values()) if aqi_nodes_dr else 0
        max_aqi_er   = max(aqi_nodes_er.values()) if aqi_nodes_er else 0
        
        # Determine which route is suggested to assess peak AQI
        suggested = route_result.get("suggested_route")
        peak_aqi = max_aqi_er if suggested == "exposure_route" else max_aqi_dr

        health_advisory = None
        if peak_aqi >= 200:
            health_advisory = (
                f"🚨 SEVERE POLLUTION (Peak AQI: {round(peak_aqi)}): "
                "Avoid any physical exertion on this route. If traveling by two-wheeler, "
                "an N95 or P100 mask is strictly required. If driving, keep windows rolled "
                "up tight and set AC to interior recirculation."
            )
        elif peak_aqi >= 120:
            if reduction < 10:
                health_advisory = (
                    f"⚠️ HIGH POLLUTION (Peak AQI: {round(peak_aqi)}): "
                    "No significantly cleaner alternate route is available. "
                    "Wear an N95 mask if exposed outside or traveling on a two-wheeler. "
                    "Keep car windows closed with AC on recirculation."
                )
            else:
                health_advisory = (
                    f"⚠️ HIGH POLLUTION (Peak AQI: {round(peak_aqi)}): "
                    "Even on the Health Route, pollution levels are elevated in "
                    "certain segments. Sensitive groups should wear masks and limit exposure."
                )
        elif peak_aqi >= 80:
            health_advisory = (
                f"ℹ️ MODERATE POLLUTION (Peak AQI: {round(peak_aqi)}): "
                "Air quality is acceptable, but there may be some health concern for a very small "
                "number of exceptionally sensitive individuals. Consider closing windows in heavy traffic."
            )

        if reduction > 0:
            explanation += (
                f"The Health Route reduces cumulative pollution exposure by "
                f"{reduction}% at the cost of "
                f"{round(er['total_km'] - dr['total_km'], 1)} extra km. "
                f"This is recommended for vulnerable individuals (children, elderly, "
                f"those with respiratory conditions)."
            )
        else:
            explanation += (
                "Both routes have comparable AQI exposure. "
                "The shorter route is recommended."
            )

        aqi_nodes_dr = dr.get("aqi_per_node", {})
        aqi_nodes_er = er.get("aqi_per_node", {})
        max_aqi_dr   = max(aqi_nodes_dr.values()) if aqi_nodes_dr else 0
        max_aqi_er   = max(aqi_nodes_er.values()) if aqi_nodes_er else 0

        return {
            "distance_route_summary": {
                "path":         " → ".join(dr["path"]),
                "distance_km":  dr["total_km"],
                "time_min":     dr["total_time_min"],
                "exposure":     dr["exposure_score"],
                "peak_aqi":     round(max_aqi_dr, 1),
                "aqi_per_node": aqi_nodes_dr,
            },
            "exposure_route_summary": {
                "path":         " → ".join(er["path"]),
                "distance_km":  er["total_km"],
                "time_min":     er["total_time_min"],
                "exposure":     er["exposure_score"],
                "peak_aqi":     round(max_aqi_er, 1),
                "aqi_per_node": aqi_nodes_er,
            },
            "exposure_reduction_pct": reduction,
            "suggested_route": route_result.get("suggested_route"),
            "recommendation":  route_result.get("recommendation"),
            "explanation":     explanation,
            "health_advisory": health_advisory,
        }
