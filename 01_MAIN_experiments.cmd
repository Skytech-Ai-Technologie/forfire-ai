@echo off
REM ForFire: run or resume the MAIN experiments.
REM Step 1: evaluate the trained model on the test images (one image at a time)
REM Step 2: evaluate the original (base) model on the same images
REM Step 3: compare the two with statistics
REM Step 4: rebuild the report
REM Safe to double-click at any time: finished steps are skipped.
cd /d "%~dp0"
python scripts\resume_pipeline.py --plan main
echo.
pause
