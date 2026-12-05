@echo off
echo ==============================================================
echo Starting Multilingual Campaign Intelligence FastAPI Server...
echo ==============================================================
python -m uvicorn backend.app.main:app --host 127.0.0.1 --port 8000 --reload
pause
