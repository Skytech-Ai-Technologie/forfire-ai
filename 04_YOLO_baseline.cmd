@echo off
REM ForFire: train and evaluate the YOLO detector baseline.
REM WARNING: this step has NOT yet been tested on this PC. Only the dataset
REM layout it needs was built and checked. If it fails, nothing else is harmed:
REM note the error and continue with the other files.
cd /d "%~dp0"
python scripts\resume_pipeline.py --plan yolo
echo.
pause
