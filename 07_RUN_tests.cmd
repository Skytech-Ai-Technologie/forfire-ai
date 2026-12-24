@echo off
REM ForFire: run the automatic tests of the project code. Does not use the graphics card.
cd /d "%~dp0"
python -m pytest -q
echo.
pause
