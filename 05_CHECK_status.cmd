@echo off
REM ForFire: show what is done and what is still to do. Starts nothing.
cd /d "%~dp0"
python scripts\resume_pipeline.py --plan all --status
echo.
pause
