@echo off
REM ForFire: stop all running ForFire work. Use only if a window is stuck.
REM Finished work is kept; the next double-click on a step file resumes it.
cd /d "%~dp0"
powershell -NoProfile -Command "$ids = Get-CimInstance Win32_Process -Filter \"Name='python.exe'\" | Where-Object { $_.CommandLine -match 'resume_pipeline|evaluate_vlm|train_vlm|train_yolo|check_decoding|evaluate_yolo' } | Select-Object -ExpandProperty ProcessId; foreach ($id in $ids) { Stop-Process -Id $id -Force -ErrorAction SilentlyContinue; Write-Output ('Stopped process ' + $id) }"
if exist "outputs\pipeline.lock" del "outputs\pipeline.lock"
echo.
pause
