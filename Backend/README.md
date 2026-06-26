# Pune AQI Decision System — Backend

Explainable RL-Based AQI Forecasting & Intelligent Advisory System using real Pune IITM station data.

## Project Structure

```
Backend/
├── data/                        ← Pune IITM station CSVs
├── models/                      ← Saved .pkl files and plots
├── graph_config.json            ← Pune road graph (nodes + edges)
├── utils.py                     ← Shared constants, CPCB formula, logging
├── data_pipeline.py             ← Data loading + preprocessing
├── prediction_model.py          ← RandomForest + LinearRegression AQI predictor
├── rl_agent.py                  ← Tabular Q-learning advisory agent
├── routing_engine.py            ← NetworkX Dijkstra routing (2 strategies)
├── explainability.py            ← SHAP, RL Q-values, route comparison
├── train_all.py                 ← One-command training orchestrator
├── main.py                      ← FastAPI server
└── requirements.txt
```

---

## Prerequisites

- Python 3.10 or higher
- pip

---

## Setup

### 1. Install dependencies

```bash
cd Backend
pip install -r requirements.txt
```

### 2. Place datasets

Copy the three IITM Pune CSVs into `Backend/data/`:

```
data/pune-alandi-iitm-2024-25.csv
data/pune-bhosari-iitm-2024-25.csv
data/pune-hadapsar-iitm-2024-25.csv
```

---

## Training

Run the full training pipeline with a single command:

```bash
python train_all.py
```

Optional arguments:

```bash
python train_all.py --episodes 2000 --rf-trees 300 --test-size 0.2
```

This will:
1. Load and clean the IITM station CSVs
2. Compute CPCB AQI for each reading
3. Train RandomForest + LinearRegression; save best model to `models/aqi_predictor.pkl`
4. Generate SHAP summary plot → `models/shap_summary.png`
5. Train Q-learning agent for 1000 episodes → `models/rl_agent.pkl`
6. Generate reward convergence plot → `models/reward_curve.png`
7. Print metrics summary

---

## Starting the API Server

```bash
uvicorn main:app --reload --port 8000
```

Interactive API docs at: **http://localhost:8000/docs**

---

## API Endpoints

| Endpoint | Method | Description |
|---|---|---|
| `/health` | GET | Server + model status |
| `/predict` | POST | Predict AQI + RL advisory + SHAP |
| `/route` | POST | Suggest distance & health routes |
| `/metrics` | GET | MAE, RMSE, R², RL reward stats |
| `/reward-curve` | GET | RL training reward history |
| `/nodes` | GET | All Pune graph nodes |
| `/graph` | GET | GeoJSON for Folium map |

---

## Example: Predict AQI

```bash
curl -X POST http://localhost:8000/predict \
  -H "Content-Type: application/json" \
  -d '{"PM25":75,"PM10":120,"NO2":35,"SO2":12,"CO":1.5,"O3":55,
       "Temperature":30,"Humidity":60,"WindSpeed":3,"TrafficProxy":0.7,
       "Hour":9,"DayOfWeek":1,"Month":2}'
```

## Example: Get Routes (PowerShell)

```powershell
$body = '{"source":"Alandi","destination":"Hadapsar"}'
Invoke-RestMethod -Uri http://localhost:8000/route -Method POST -Body $body -ContentType "application/json"
```

---

## RL Reward Function

The advisory agent uses a CPCB-aligned 6-tier reward function:

| AQI Range | Category | Optimal Action |
|---|---|---|
| 0–50 | Good | No Alert (+8) |
| 51–100 | Satisfactory | No Alert (+6) or Mild (+4) |
| 101–200 | Moderate | Mild Advisory (+8) |
| 201–300 | Poor | Strong Warning (+10) |
| 301–400 | Very Poor | Strong/Alt Route (+12) |
| 401–500 | Severe | Strong/Alt Route (+15) |

Under-warning during Severe AQI incurs a –20 penalty.

---

## Routing Algorithm

Two routes are computed using **Dijkstra's algorithm** on a NetworkX graph of 12 Pune areas:

- **Route A (Shortest Distance)** — weight = `distance_km`
- **Route B (Least Exposure)** — weight = `((AQI_u + AQI_v) / 2) × travel_time_min`

Exposure reduction % is reported for every query.

---

## Technology Stack

| Component | Technology |
|---|---|
| ML Prediction | scikit-learn (RandomForest, LinearRegression) |
| RL Advisory | Tabular Q-Learning (custom) |
| Routing | NetworkX (Dijkstra) |
| Explainability | SHAP (TreeExplainer) |
| API | FastAPI + Uvicorn |
| Frontend | Streamlit + Folium |
| Data | Pune IITM 2024–25 (15-min interval) |
