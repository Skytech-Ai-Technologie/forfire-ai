@echo off
REM ForFire: run or resume EVERYTHING in order: main, extra, YOLO baseline.
REM Safe to double-click at any time: finished steps are skipped.
cd /d "%~dp0"
python scripts\resume_pipeline.py --plan all
echo.
pause
