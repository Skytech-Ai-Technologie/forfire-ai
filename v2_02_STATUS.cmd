@echo off
REM ForFire v2: show what is done and what is left. Starts nothing.
cd /d "%~dp0"
set "PY=python"
if not exist "%PY%" set "PY=python"
"%PY%" scripts\resume_v2_pipeline.py --plan all --status
echo.
pause
