@echo off
REM ForFire: analyse one image with the trained model.
REM Either drag an image file onto this icon, or double-click and type its path.
REM The result is an AI prediction that requires human verification.
cd /d "%~dp0"
setlocal
if "%~1"=="" (
  set /p IMG=Path of the image file:
) else (
  set IMG=%~1
)
set /p ADP=Adapter folder, Enter = trained model full_e1_native_r8:
if "%ADP%"=="" set ADP=outputs\adapters\full_e1_native_r8
set HF_HUB_OFFLINE=1
set PYTHONIOENCODING=utf-8
python scripts\run_inference.py --image "%IMG%" --adapter "%ADP%"
echo.
echo The annotated image is saved in outputs\inference
pause
