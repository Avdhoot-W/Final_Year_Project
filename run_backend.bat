@echo off
echo =========================================
echo  Pune AQI System — Backend (FastAPI)
echo  http://localhost:8000
echo  API Docs: http://localhost:8000/docs
echo =========================================
cd /d "d:\Final_Year_Project\Backend"
python -m uvicorn main:app --host 0.0.0.0 --port 8000 --reload
pause
