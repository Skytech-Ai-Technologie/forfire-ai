@echo off
REM ForFire: rebuild the tables, figures and summary report from finished results.
REM Takes about one minute and does not use the graphics card.
REM Output: outputs\report\summary.md, outputs\tables\*.csv, outputs\figures\*.png
cd /d "%~dp0"
python scripts\build_report.py
echo.
pause
