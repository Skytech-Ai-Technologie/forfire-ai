@echo off
REM ForFire: run or resume the MAIN experiments (same as 01_MAIN_experiments.cmd).
cd /d "%~dp0"
python scripts\resume_pipeline.py --plan main
echo.
pause
