





# Eco-Route: AI-Powered AQI Forecasting & Clean Routing
https://github.com/user-attachments/assets/84c078c0-23b1-4f1b-ba25-da3d220d2f30

An intelligent, full-stack application that leverages Machine Learning to forecast Air Quality Index (AQI) and provides users with an optimized route planner. It calculates routes balancing shortest distance and minimal pollution exposure using Dijkstra's algorithm and Open Source Routing Machine (OSRM).

## 🚀 Key Features

* **AQI Forecasting System**: Machine Learning models (Scikit-Learn) integrated with historical data for predicting region-specific Air Quality Index.
* **Eco-Routing Engine**: Custom route planning utilizing Dijkstra's algorithm mapped over real-world road networks (via OSRM) to output routes with minimal geographical distance and optimal air quality.
* **Interactive Map UI**: A modern Google Maps-like interface built with React, Vite, and Leaflet/Mapbox for seamless user navigation.
* **Responsive Dashboard**: Displays real-time live zone AQI data, system health, and forecasts in a compact, highly cohesive layout. 
* **Containerized Deployment**: Ready-to-use Docker implementation (`docker-compose.yml`) ensuring identical and smooth cross-platform execution.

## 🛠️ Technology Stack

* **Frontend**: React.js, TypeScript, Vite, Tailwind CSS (or Vanilla CSS)
* **Backend**: Python, FastAPI, Pydantic, Uvicorn
* **Data & Machine Learning**: Pandas, NumPy, Scikit-Learn, SHAP, NetworkX
* **Deployment**: Docker, Docker Compose

## ⚙️ Getting Started

### Prerequisites

* [Docker Desktop](https://www.docker.com/products/docker-desktop/) installed on your machine.
* *Or* Python 3.10+ and Node.js v18+ for local manual running.

### Option 1: Run with Docker (Recommended)

1. Clone the repository:
   ```bash
   git clone <your-github-repo-url>
   cd Final_Year_Project
   ```
2. Start the application stack:
   ```bash
   docker-compose up --build
   ```
3. Open your browser and navigate to `http://localhost` (Frontend) or `http://localhost:8000/docs` (Backend API).

### Option 2: Run Locally (Manual)

#### Backend
1. Navigate to the `Backend` directory: `cd Backend`
2. Install dependencies: `pip install -r requirements.txt`
3. Run the server: `run_backend.bat` _(or `uvicorn main:app --reload` on Mac/Linux)_

#### Frontend
1. Navigate to the `Frontend` directory: `cd Frontend`
2. Install dependencies: `npm install`
3. Start Vite dev server: `run_frontend.bat` _(or `npm run dev` on Mac/Linux)_

## 🔮 Future Enhancements
* Incorporating real-time traffic data into the routing algorithm.
* Mobile application support.
