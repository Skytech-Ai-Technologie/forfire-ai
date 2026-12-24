@echo off
REM ForFire: open the dashboard in your browser. Close this window to stop it.
REM It shows only results that already exist on the disk.
cd /d "%~dp0"
python -m streamlit run app\main.py
pause
