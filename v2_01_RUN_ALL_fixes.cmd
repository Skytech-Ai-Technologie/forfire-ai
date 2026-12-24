@echo off
REM ForFire v2: run or resume ALL reviewer-fix steps, in order.
REM   Fix A  valid-only / schema-valid comparison        (no GPU, seconds)
REM   Fix B  two extra seeds of the vision+language LoRA (~5 GPU-hours)
REM   Fix C  single-image re-evaluation of the headline model (~5 GPU-hours)
REM   Fix D  repeat timing of the language-only training  (~20-110 minutes)
REM   Fix E  YOLO confidence threshold tuning on validation (~10 minutes)
REM   Fix F  annotation audit sheets                     (no GPU, seconds)
REM   then rebuild reports, paper numbers, figures, PDF and DOCX
REM Fully offline. Safe to double-click again after any interruption:
REM finished steps are skipped, training resumes from its last checkpoint,
REM evaluation skips images already saved. Do not start two runners at once.
cd /d "%~dp0"
set "PY=python"
set HF_HUB_OFFLINE=1
set TRANSFORMERS_OFFLINE=1
set HF_DATASETS_OFFLINE=1
"%PY%" scripts\resume_v2_pipeline.py --plan all
echo.
pause
