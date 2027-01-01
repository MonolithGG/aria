@echo off
setlocal
cd /d "%~dp0"
set "PYTHONUTF8=1"
if not exist .venv\Scripts\python.exe call preparar.cmd
if errorlevel 1 exit /b 1
.venv\Scripts\python.exe tests\evaluate.py --bench-only
if errorlevel 1 exit /b 1
echo Resultados em reports\aria-performance.csv
pause
