@echo off
REM ForFire v2 Fix F (part 1): build the annotation audit CSV and contact
REM sheets for human review (60 random test images + 40 model errors).
REM No GPU, no internet. Outputs in outputs\audit\
REM The human step (filling audit_verdict in audit_template.csv) stays manual.
cd /d "%~dp0"
set "PY=python"
if not exist "%PY%" set "PY=python"
set HF_HUB_OFFLINE=1
"%PY%" scripts\resume_v2_pipeline.py --plan audit
echo.
pause
