@echo off
REM ForFire: run or resume the EXTRA experiments (about 16 hours of GPU time).
REM   decoding stability check, batched evaluation of the main model,
REM   repeat seed, 512-pixel images, folder-split training, vision LoRA.
REM Run this only after 01_MAIN_experiments has said "All steps finished."
REM Safe to double-click at any time: finished steps are skipped and an
REM interrupted training run continues from its last checkpoint.
cd /d "%~dp0"
python scripts\resume_pipeline.py --plan ablations
echo.
pause
