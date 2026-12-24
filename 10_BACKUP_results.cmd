@echo off
REM ForFire: copy all results, trained models and reports to a backup folder
REM named D:\ForFire_backup_<date>_<time>. Nothing is deleted or overwritten.
cd /d "%~dp0"
setlocal
for /f %%I in ('powershell -NoProfile -Command "Get-Date -Format yyyyMMdd_HHmmss"') do set STAMP=%%I
if "%STAMP%"=="" set STAMP=manual
set DEST=D:\ForFire_backup_%STAMP%
mkdir "%DEST%" 2>nul
for %%D in (metrics reports report tables figures adapters runs) do (
  if exist "outputs\%%D" xcopy "outputs\%%D" "%DEST%\%%D\" /E /I /Y >nul
)
if exist "outputs\experiments.json" copy /Y "outputs\experiments.json" "%DEST%\" >nul
if exist "data\processed" xcopy "data\processed" "%DEST%\data_processed\" /E /I /Y >nul
echo.
echo Backup saved to %DEST%
dir /b "%DEST%"
pause
