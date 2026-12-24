@echo off
REM ForFire v2 Fix D: repeat the language-only training run with identical
REM settings and seed (about 20-110 minutes on the GPU), then audit wall-clock
REM time, steps, FLOPs and loss across every training run.
REM Works offline. Safe to re-run: training resumes from its last checkpoint.
cd /d "%~dp0"
set "PY=python"
if not exist "%PY%" set "PY=python"
set HF_HUB_OFFLINE=1
set TRANSFORMERS_OFFLINE=1
set HF_DATASETS_OFFLINE=1
"%PY%" scripts\resume_v2_pipeline.py --plan timing
echo.
pause
