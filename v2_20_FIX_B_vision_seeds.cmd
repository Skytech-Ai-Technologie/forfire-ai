@echo off
REM ForFire v2 Fix B: two extra training seeds of the vision+language LoRA.
REM Trains seed 1234 and seed 2025 (about 20-110 minutes each), evaluates each
REM with the batched protocol (about 2.2 hours each), runs paired comparisons
REM against the first seed and summarises seed variance.
REM Works offline. Safe to re-run: finished steps are skipped and interrupted
REM training/evaluation continues where it stopped.
cd /d "%~dp0"
set "PY=python"
if not exist "%PY%" set "PY=python"
set HF_HUB_OFFLINE=1
set TRANSFORMERS_OFFLINE=1
set HF_DATASETS_OFFLINE=1
"%PY%" scripts\resume_v2_pipeline.py --plan seeds
echo.
pause
