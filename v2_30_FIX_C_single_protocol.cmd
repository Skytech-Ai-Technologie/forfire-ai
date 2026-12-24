@echo off
REM ForFire v2 Fix C: evaluate the headline vision+language model ONE IMAGE AT
REM A TIME on the full test set (about 5 GPU-hours), then compare it with the
REM base model under the same protocol and with its own batched-8 evaluation.
REM Works offline. Safe to re-run: finished images are skipped.
cd /d "%~dp0"
set "PY=python"
if not exist "%PY%" set "PY=python"
set HF_HUB_OFFLINE=1
set TRANSFORMERS_OFFLINE=1
set HF_DATASETS_OFFLINE=1
"%PY%" scripts\resume_v2_pipeline.py --plan single
echo.
pause
