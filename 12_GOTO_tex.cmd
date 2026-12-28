@echo off
REM Paste or type a word/sentence from the PDF; jumps the cursor in TeXstudio
REM to the exact place in paper\main.tex.
cd /d "%~dp0"
set /p PHRASE=Text from the PDF:
if "%PHRASE%"=="" goto :eof
set "PY=python"
"%PY%" scripts\goto_tex.py "%PHRASE%"
if errorlevel 1 (
  echo.
  echo Not found. Try a shorter unique phrase, or use Ctrl+Click directly
  echo in the PDF inside TeXstudio (SyncTeX).
  pause
)
