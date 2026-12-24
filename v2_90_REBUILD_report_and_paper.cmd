@echo off
REM ForFire v2: rebuild every report, the paper numbers, figures, PDF and DOCX
REM from whatever results exist right now. No GPU, no internet, about 1 minute.
REM Runs: build_report.py, build_results_doc.py, build_v2_report.py,
REM       make_paper_numbers.py, make_paper_figures.py, pdflatex x2, make_docx.py
cd /d "%~dp0"
set "PY=python"
if not exist "%PY%" set "PY=python"
"%PY%" scripts\resume_v2_pipeline.py --plan report
echo.
pause
