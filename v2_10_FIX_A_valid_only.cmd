@echo off
REM ForFire v2 Fix A: separate format compliance from scene understanding.
REM Reports schema-valid rate, accuracy over all images, accuracy among
REM schema-valid outputs, and a paired valid-only comparison against base.
REM No GPU, no internet. Writes outputs\reports\valid_only_comparison.json
cd /d "%~dp0"
set "PY=python"
if not exist "%PY%" set "PY=python"
set HF_HUB_OFFLINE=1
"%PY%" scripts\resume_v2_pipeline.py --plan valid_only
echo.
pause
