@echo off
REM ForFire v2 Fix F (part 2): evaluate the headline model on your external or
REM hard-negative image set (fog, steam, dust, sunset, other cameras ...).
REM BEFORE running: put images in data\external\images and labels in
REM data\external\labels.csv with columns  image,scene_label
REM (scene_label: fire_only, smoke_only, fire_and_smoke, neither; hard negatives
REM are labelled neither). If the files are missing, this window explains it.
REM Offline. Safe to re-run: images already predicted are skipped.
cd /d "%~dp0"
set "PYU=python"
if not exist "%PYU%" set "PYU=python"
set HF_HUB_OFFLINE=1
set TRANSFORMERS_OFFLINE=1
set HF_DATASETS_OFFLINE=1
"%PYU%" scripts\evaluate_custom_set.py --adapter outputs\adapters\full_e1_visionlora --images data\external\images --labels data\external\labels.csv --name external
echo.
pause
