# Eco-Route Project Guide

## What The App Does

Eco-Route predicts Pune AQI, explains the prediction, gives a health advisory, and compares normal routing with lower-pollution routing.

## Main Parts

| Part | Location | Used For | Why It Is Used |
|---|---|---|---|
| React + Vite UI | `Frontend/` | Dashboard, prediction form, route planner, analytics charts | Fast interactive web UI with TypeScript safety |
| FastAPI backend | `Backend/main.py` | Serves prediction, routing, analytics, model images, and health APIs | Lightweight Python API, easy OpenAPI docs at `/docs` |
| Random Forest model | `Backend/prediction_model.py` | Predicts AQI from pollutant/weather/time inputs | Handles nonlinear pollution patterns better than linear regression |
| Linear Regression | `Backend/prediction_model.py` | Baseline comparison | Shows that Random Forest improves model quality |
| StandardScaler | `Backend/models/scaler.pkl` | Scales prediction inputs before inference | Keeps inference consistent with training |
| Q-learning agent | `Backend/rl_agent.py` | Chooses advisory action from predicted AQI | Learns advisory severity with CPCB-aligned rewards |
| SHAP | `Backend/explainability.py` | Feature contribution explanation | Shows which inputs pushed the prediction most |
| NetworkX routing | `Backend/routing_engine.py` | Computes shortest and least-exposure route | Dijkstra is reliable for graph route comparison |
| Recharts | `Frontend/src/pages/Analytics.tsx` | Line/bar charts for AQI, rewards, metrics | Simple responsive charting in React |
| Leaflet map | `Frontend/src/components/MapView.tsx` | Interactive route and AQI map | Lightweight map rendering with markers and polylines |
| OSRM public route API | `MapView.tsx` | Real road geometry and estimated drive duration | Makes map routes follow roads instead of straight graph edges |

## Working UI Sections

| Section | Route | Backend APIs | Status |
|---|---|---|---|
| Dashboard | `/` | `/health`, `/zone-aqi` | Shows service status and current zone AQI |
| Predict | `/predict` | `/predict` | Presets, manual inputs, AQI gauge, RL advisory, SHAP/importance chart |
| Route Planner | `/route` | `/nodes`, `/route` | Source/destination selectors, swap, clear, map route comparison |
| Analytics | `/analytics` | `/analytics` | Hourly zone AQI, current zone comparison, ML metrics, RL rewards |

## Run Locally

Backend:

```powershell
cd D:\Final_Year_Project\Backend
D:\Final_Year_Project\.venv\Scripts\python.exe -m uvicorn main:app --host 127.0.0.1 --port 8000
```

Frontend:

```powershell
cd D:\Final_Year_Project\Frontend
npm run dev -- --host 127.0.0.1
```

Open:

- Frontend: `http://127.0.0.1:5173`
- Backend docs: `http://127.0.0.1:8000/docs`
- Health check: `http://127.0.0.1:8000/health`

## Important Notes

- Analytics works from the backend `/analytics` endpoint. It now includes `current_hour` and `current_zone_aqi`, so the current-zone bar chart uses current data instead of a fixed noon value.
- Route planning requires the backend. Static nodes are only for showing a map fallback, not for calculating new routes.
- OSRM is an external public service. If the internet is unavailable, the route still displays using graph coordinates, but live road geometry/time may be missing.
- Current model files were trained with a different scikit-learn version than the installed one, so Python prints warnings while loading. For a clean final demo, retrain with the current environment using `python train_all.py`.

## Suggested UI Improvements Already Applied

- Analytics refresh button and current-hour zone comparison.
- Prediction scenario presets and reset.
- Route swap and clear buttons.
- Route calculation now explicitly requires the backend.
