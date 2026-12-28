@echo off
REM Launch ForFire AI: real-time fire/smoke dashboard on http://127.0.0.1:8000
REM Uses the local Qwen3-VL-2B base model + full_e1_visionlora adapter.
cd /d "%~dp0"
set "PY=C:\Users\LENOVO\.unsloth\studio\unsloth_studio\Scripts\python.exe"
if not exist "%PY%" set "PY=python"
set HF_HUB_OFFLINE=1
set TRANSFORMERS_OFFLINE=1
set PYTHONIOENCODING=utf-8
echo Starting ForFire AI dashboard...
echo Open http://127.0.0.1:8000 in your browser (camera needs localhost via Chrome/Edge).
echo Leave this window open while using the dashboard. Press Ctrl+C to stop.
start "" http://127.0.0.1:8000
"%PY%" -m uvicorn app.server:app --host 127.0.0.1 --port 8000
pause
