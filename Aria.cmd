@echo off
setlocal
set "PYTHONUTF8=1"
if not exist "%~dp0.venv\Scripts\python.exe" (
    echo Run preparar.cmd once to install Python dependencies.
    exit /b 1
)
"%~dp0.venv\Scripts\python.exe" "%~dp0aria.py" %*
exit /b %errorlevel%
