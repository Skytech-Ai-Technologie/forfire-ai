@echo off
REM ForFire v2 Fix E: tune the YOLO detector's scene confidence threshold on
REM the validation split, sweep the threshold, evaluate the test split once at
REM the chosen threshold, and run paired comparisons against the VLM.
REM Uses the already trained weights (no training, no internet, about 10 min).
REM Safe to re-run; results overwrite outputs\metrics\yolo26n_dfire_tuned_test.json
cd /d "%~dp0"
set "PY=python"
if not exist "%PY%" set "PY=python"
set HF_HUB_OFFLINE=1
set TRANSFORMERS_OFFLINE=1
set HF_DATASETS_OFFLINE=1
"%PY%" scripts\resume_v2_pipeline.py --plan yolo
echo.
pause
