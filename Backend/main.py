"""
main.py — FastAPI backend for the Pune AQI Decision System.

Endpoints
---------
GET  /health        Liveness check
POST /predict       Predict AQI + advisory + SHAP values
POST /route         Compute distance & exposure routes between two Pune nodes
GET  /metrics       ML model evaluation metrics
GET  /reward-curve  RL reward history
GET  /nodes         All graph node IDs (for frontend dropdowns)
GET  /graph         Full graph GeoJSON (nodes + edges)

Models are loaded once at startup via FastAPI's lifespan context.
"""

from __future__ import annotations

import os
try:
    from dotenv import load_dotenv
    load_dotenv()
except ImportError:
    pass

import asyncio
import httpx

import json
import logging
from contextlib import asynccontextmanager
from pathlib import Path
from typing import Any, Dict, List, Optional

import numpy as np
from fastapi import FastAPI, HTTPException
from fastapi.middleware.cors import CORSMiddleware
from fastapi.responses import FileResponse
from pydantic import BaseModel, Field

try:
    from .utils import PATHS, ACTION_LABELS, aqi_to_category, setup_logging
except ImportError:
    from utils import PATHS, ACTION_LABELS, aqi_to_category, setup_logging

setup_logging()
logger = logging.getLogger("aqi_system.api")

# ---------------------------------------------------------------------------
# Application state (models loaded at startup)
# ---------------------------------------------------------------------------

_state: Dict[str, Any] = {}


@asynccontextmanager
async def lifespan(app: FastAPI):
    """Load all models once when the server starts."""
    logger.info("Loading models …")
    try:
        try:
            from .prediction_model import AQIPredictor
        except ImportError:
            from prediction_model import AQIPredictor
        _state["predictor"] = AQIPredictor.load()
        logger.info("AQI Predictor loaded.")
    except Exception as e:
        logger.error("Failed to load predictor: %s", e)
        _state["predictor"] = None

    try:
        try:
            from .rl_agent import QLearningAgent
        except ImportError:
            from rl_agent import QLearningAgent
        _state["agent"] = QLearningAgent.load()
        logger.info("RL Agent loaded.")
    except Exception as e:
        logger.error("Failed to load RL agent: %s", e)
        _state["agent"] = None

    try:
        try:
            from .routing_engine import RoutingEngine
        except ImportError:
            from routing_engine import RoutingEngine
        engine = RoutingEngine()
        engine.load_graph()
        _state["routing"] = engine
        logger.info("Routing engine loaded.")
    except Exception as e:
        logger.error("Failed to load routing engine: %s", e)
        _state["routing"] = None

    try:
        from sklearn.preprocessing import StandardScaler
        import joblib
        _state["scaler"] = joblib.load(PATHS["scaler"])
        logger.info("Scaler loaded.")
    except Exception as e:
        logger.warning("Scaler not found: %s", e)
        _state["scaler"] = None

    # Load SHAP explainer lazily (heavier init)
    _state["shap_explainer"] = None

    # Load per-zone hourly AQI stats for routing
    zone_stats_path = PATHS.get("zone_stats")
    if zone_stats_path and zone_stats_path.exists():
        try:
            with open(zone_stats_path, encoding="utf-8") as f:
                _state["zone_stats"] = json.load(f)
            logger.info("Zone stats loaded (%d zones).", len(_state["zone_stats"]))
        except Exception as e:
            logger.warning("Zone stats load failed: %s", e)
            _state["zone_stats"] = None
    else:
        _state["zone_stats"] = None

    logger.info("Server ready.")
    yield
    logger.info("Server shutting down.")
    _state.clear()


# ---------------------------------------------------------------------------
# App initialisation
# ---------------------------------------------------------------------------

app = FastAPI(
    title="Pune AQI Decision System",
    description=(
        "Explainable RL-Based AQI Forecasting and Intelligent Advisory API. "
        "Provides AQI prediction, CPCB-aligned advisory, and optimum route suggestions."
    ),
    version="1.0.0",
    lifespan=lifespan,
)

_ALLOWED_ORIGINS = [
    o.strip()
    for o in os.getenv("ALLOWED_ORIGINS", "*").split(",")
    if o.strip()
]

app.add_middleware(
    CORSMiddleware,
    allow_origins=_ALLOWED_ORIGINS,
    allow_methods=["*"],
    allow_headers=["*"],
    allow_credentials=True,
)

# ---------------------------------------------------------------------------
# Pydantic Schemas
# ---------------------------------------------------------------------------

class PredictRequest(BaseModel):
    PM25:        float = Field(..., ge=0, description="PM2.5 µg/m³")
    PM10:        float = Field(..., ge=0, description="PM10 µg/m³")
    NO2:         float = Field(0.0, ge=0, description="NO2 µg/m³")
    SO2:         float = Field(0.0, ge=0, description="SO2 µg/m³")
    CO:          float = Field(0.0, ge=0, description="CO mg/m³")
    O3:          float = Field(0.0, ge=0, description="Ozone µg/m³")
    Temperature: float = Field(25.0, description="°C")
    Humidity:    float = Field(60.0, ge=0, le=100, description="RH %")
    WindSpeed:   float = Field(2.0, ge=0, description="m/s")
    TrafficProxy: float = Field(0.5, ge=0, le=1, description="0=low, 1=high")
    Hour:        int   = Field(12, ge=0, le=23)
    DayOfWeek:   int   = Field(1,  ge=0, le=6)
    Month:       int   = Field(1,  ge=1, le=12)


class RouteRequest(BaseModel):
    source:      str = Field(..., description="Starting node ID, e.g. 'Alandi'")
    destination: str = Field(..., description="Destination node ID, e.g. 'Hadapsar'")
    zone_aqi:    Optional[Dict[str, float]] = Field(
        None,
        description="Optional AQI override per zone {'Alandi':..., 'Bhosari':..., 'Hadapsar':...}",
    )


# ---------------------------------------------------------------------------
# Helpers
# ---------------------------------------------------------------------------

def _get_shap_explainer():
    """Lazy-init SHAP explainer on first prediction request."""
    if _state.get("shap_explainer") is not None:
        return _state["shap_explainer"]

    predictor = _state.get("predictor")
    if predictor is None:
        return None
    try:
        try:
            from .explainability import PredictionExplainer
        except ImportError:
            from explainability import PredictionExplainer
        import pandas as pd
        # Use a minimal single-row background (sufficient for inference)
        feature_names = predictor.feature_names
        X_bg = pd.DataFrame([{f: 0.0 for f in feature_names}])
        exp = PredictionExplainer(predictor.best_model, feature_names, X_bg)
        _state["shap_explainer"] = exp
        return exp
    except Exception as e:
        logger.warning("SHAP explainer init failed: %s", e)
        return None


def _scale_features(features: Dict[str, float]) -> Dict[str, float]:
    """Apply StandardScaler to request features if scaler is available."""
    scaler = _state.get("scaler")
    if scaler is None:
        return features
    import pandas as pd
    predictor = _state.get("predictor")
    if predictor is None:
        return features
    feature_names = predictor.feature_names
    row = pd.DataFrame([{k: features.get(k, 0.0) for k in feature_names}])
    scaled = scaler.transform(row)
    return {k: float(scaled[0][i]) for i, k in enumerate(feature_names)}


def _default_zone_aqi() -> Dict[str, float]:
    """Fallback zone AQI using historical IITM Pune averages."""
    return {"Alandi": 172.3, "Bhosari": 131.5, "Hadapsar": 264.9, "Central": 189.6}


def _zone_aqi_for_hour(hour: int) -> Dict[str, float]:
    """Return zone AQI from loaded stats (or historical fallback)."""
    zone_stats = _state.get("zone_stats")
    if zone_stats:
        h = str(hour)
        result = {}
        for zone in ["Alandi", "Bhosari", "Hadapsar", "Central"]:
            result[zone] = zone_stats.get(zone, {}).get(h, _default_zone_aqi().get(zone, 150.0))
        return result
    return _default_zone_aqi()


# ---------------------------------------------------------------------------
# Endpoints
# ---------------------------------------------------------------------------

@app.get("/health", tags=["Utility"])
def health_check() -> Dict[str, Any]:
    """Liveness check — confirms all components are loaded."""
    return {
        "status": "ok",
        "predictor_loaded": _state.get("predictor") is not None,
        "rl_agent_loaded":  _state.get("agent") is not None,
        "routing_loaded":   _state.get("routing") is not None,
    }


@app.post("/predict", tags=["Prediction"])
def predict(request: PredictRequest) -> Dict[str, Any]:
    """
    Predict AQI from input features, return RL advisory, SHAP values, and Q-values.

    Returns
    -------
    JSON with: predicted_aqi, aqi_category, advisory_action, action_label,
               shap_values, q_values, rl_explanation
    """
    predictor = _state.get("predictor")
    agent     = _state.get("agent")

    if predictor is None:
        raise HTTPException(status_code=503, detail="Prediction model not loaded. Run train_all.py first.")
    if agent is None:
        raise HTTPException(status_code=503, detail="RL agent not loaded. Run train_all.py first.")

    raw_features = request.model_dump()
    scaled_features = _scale_features(raw_features)

    # 1. Predict AQI
    predicted_aqi = predictor.predict(scaled_features)

    # 2. RL Advisory
    try:
        from .explainability import RLExplainer
    except ImportError:
        from explainability import RLExplainer
    rl_explanation = RLExplainer.explain_action(agent, predicted_aqi)

    # 3. SHAP values (best-effort)
    shap_values: Dict = {}
    shap_explainer = _get_shap_explainer()
    if shap_explainer is not None:
        try:
            import pandas as pd
            X_inst = pd.DataFrame([scaled_features])[predictor.feature_names]
            shap_values = shap_explainer.get_feature_contributions(X_inst)
        except Exception as e:
            logger.warning("SHAP inference failed: %s", e)

    # 4. Feature importance (from model)
    feature_importance = predictor.get_feature_importance()

    return {
        "predicted_aqi":    predicted_aqi,
        "aqi_category":     aqi_to_category(predicted_aqi),
        "advisory_action":  rl_explanation["selected_action"],
        "action_label":     rl_explanation["action_label"],
        "q_values":         rl_explanation["q_values"],
        "rl_reasoning":     rl_explanation["reasoning"],
        "shap_values":      shap_values,
        "feature_importance": feature_importance,
        "input_features":   raw_features,
    }


@app.post("/route", tags=["Routing"])
def get_route(request: RouteRequest) -> Dict[str, Any]:
    """
    Compute both distance-optimal and AQI-exposure-optimal Pune routes.

    Automatically predicts zone AQI from time features if not provided.

    Returns
    -------
    JSON with: distance_route, exposure_route, recommendation,
               exposure_reduction_pct, route explanation
    """
    engine = _state.get("routing")
    if engine is None:
        raise HTTPException(status_code=503, detail="Routing engine not loaded.")

    # Build or use provided zone AQI
    zone_aqi = request.zone_aqi
    if zone_aqi is None:
        zone_stats = _state.get("zone_stats")
        if zone_stats:
            # Use hourly historical averages from generated zone stats
            import datetime
            zone_aqi = _zone_aqi_for_hour(datetime.datetime.now().hour)
        else:
            # No live data — use static per-node AQI already in the graph
            zone_aqi = None   # find_routes(zone_aqi=None) skips update_zone_aqi()

    # Validate nodes
    node_ids = engine.get_node_ids()
    for node_label, node_id in [("source", request.source), ("destination", request.destination)]:
        if node_id not in node_ids:
            raise HTTPException(
                status_code=400,
                detail=f"Unknown {node_label} node '{node_id}'. Valid nodes: {node_ids}",
            )

    result = engine.find_routes(request.source, request.destination, zone_aqi=zone_aqi)

    # Add route explanation
    try:
        from .explainability import RouteExplainer
    except ImportError:
        from explainability import RouteExplainer
    explanation = RouteExplainer.explain(result)

    return {**result, "explanation": explanation}


@app.get("/metrics", tags=["Evaluation"])
def get_metrics() -> Dict[str, Any]:
    """
    Return ML model evaluation metrics and RL cumulative reward.

    Reads from cached metrics.json for fast response.
    """
    ml_metrics: Dict = {}
    rl_metrics: Dict = {}

    # ML metrics
    metrics_path = PATHS["metrics_cache"]
    if metrics_path.exists():
        with open(metrics_path) as f:
            ml_metrics = json.load(f)
    elif _state.get("predictor"):
        ml_metrics = _state["predictor"].get_metrics()

    # RL metrics
    agent = _state.get("agent")
    if agent:
        history = agent.reward_history
        rl_metrics = {
            "cumulative_reward": round(agent.get_cumulative_reward(), 2),
            "avg_reward_last100": round(float(np.mean(history[-100:])) if history else 0.0, 2),
            "total_episodes": len(history),
        }

    return {"prediction_metrics": ml_metrics, "rl_metrics": rl_metrics}


@app.get("/reward-curve", tags=["Evaluation"])
def get_reward_curve() -> Dict[str, Any]:
    """Return the full RL reward history list for plotting on the frontend."""
    agent = _state.get("agent")
    if agent is None:
        raise HTTPException(status_code=503, detail="RL agent not loaded.")
    return {
        "reward_history": agent.reward_history,
        "episodes": len(agent.reward_history),
    }


@app.get("/nodes", tags=["Routing"])
def get_nodes() -> Dict[str, Any]:
    """Return all Pune graph node IDs and metadata (for frontend dropdowns)."""
    engine = _state.get("routing")
    if engine is None:
        raise HTTPException(status_code=503, detail="Routing engine not loaded.")
    return {"nodes": engine.get_all_nodes()}


@app.get("/graph", tags=["Routing"])
def get_graph_geojson() -> Dict[str, Any]:
    """Return the full graph as a GeoJSON FeatureCollection for Folium rendering."""
    engine = _state.get("routing")
    if engine is None:
        raise HTTPException(status_code=503, detail="Routing engine not loaded.")
    return engine.graph_to_geojson()


@app.get("/zone-stats", tags=["Routing"])
def get_zone_stats() -> Dict[str, Any]:
    """Return per-zone hourly AQI statistics for display on the frontend."""
    zone_stats = _state.get("zone_stats")
    
    import datetime
    current_hour = datetime.datetime.now().hour
    current_aqi  = _zone_aqi_for_hour(current_hour)

    if zone_stats is None:
        return {"zone_stats": None, "fallback": current_aqi}
        
    return {
        "zone_stats": zone_stats,
        "current_hour": current_hour,
        "current_zone_aqi": current_aqi,
    }





@app.get("/models/shap-summary", tags=["Explainability"])
def get_shap_summary_image():
    """Return the SHAP summary PNG generated during training."""
    path = PATHS["shap_summary"]
    if not path.exists():
        raise HTTPException(status_code=404, detail="SHAP summary image not found. Run train_all.py first.")
    return FileResponse(str(path), media_type="image/png")


@app.get("/models/reward-curve", tags=["Explainability"])
def get_reward_curve_image():
    """Return the RL reward convergence PNG generated during training."""
    path = PATHS["reward_curve"]
    if not path.exists():
        raise HTTPException(status_code=404, detail="Reward curve image not found. Run train_all.py first.")
    return FileResponse(str(path), media_type="image/png")


@app.get("/zone-aqi", tags=["Routing"])
def get_current_zone_aqi() -> Dict[str, Any]:
    """
    Return the current hour's AQI for every zone.

    Used by the React Dashboard to display live zone AQI cards.
    Falls back to historical averages if zone_stats is not loaded.
    """
    import datetime
    current_hour = datetime.datetime.now().hour
    current_aqi = _zone_aqi_for_hour(current_hour)
    return {
        "hour": current_hour,
        "zone_aqi": {
            zone: {
                "aqi": round(aqi, 1),
                "category": aqi_to_category(aqi),
            }
            for zone, aqi in current_aqi.items()
        },
    }


@app.get("/analytics", tags=["Evaluation"])
def get_analytics() -> Dict[str, Any]:
    """
    Return per-zone hourly AQI series for chart rendering, ML metrics,
    and RL reward history — all on one call for the Analytics page.
    """
    import datetime

    current_hour = datetime.datetime.now().hour

    # Zone hourly AQI
    zone_stats = _state.get("zone_stats")
    zone_hourly: Dict[str, List[Dict]] = {}
    if zone_stats:
        for zone, hourly in zone_stats.items():
            zone_hourly[zone] = [
                {"hour": int(h), "aqi": round(float(v), 1)}
                for h, v in sorted(hourly.items(), key=lambda x: int(x[0]))
            ]

    # ML metrics
    ml_metrics: Dict = {}
    metrics_path = PATHS["metrics_cache"]
    if metrics_path.exists():
        with open(metrics_path) as f:
            ml_metrics = json.load(f)

    # RL reward history (capped at 200 points for chart performance)
    agent = _state.get("agent")
    reward_history: List[float] = []
    if agent and agent.reward_history:
        history = agent.reward_history
        step = max(1, len(history) // 200)
        reward_history = [round(float(v), 2) for v in history[::step]]

    return {
        "zone_hourly_aqi": zone_hourly,
        "current_hour": current_hour,
        "current_zone_aqi": _zone_aqi_for_hour(current_hour),
        "ml_metrics": ml_metrics,
        "reward_history": reward_history,
    }

if __name__ == "__main__":
    import uvicorn
    # When run directly, start the uvicorn ASGI server
    uvicorn.run("main:app", host="0.0.0.0", port=8000, reload=True)
