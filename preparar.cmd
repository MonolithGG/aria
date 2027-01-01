@echo off
setlocal
cd /d "%~dp0"
set "PYTHONUTF8=1"
set "REQ=requirements.txt"
if /I "%~1"=="--tests" set "REQ=tests-requirements.txt"
where uv.exe >nul 2>nul
if errorlevel 1 goto regular
if not exist ".venv\Scripts\python.exe" uv venv --python 3.12 .venv
if errorlevel 1 exit /b 1
uv pip install --python .venv\Scripts\python.exe -r "%REQ%"
if errorlevel 1 exit /b 1
goto model
:regular
if not exist ".venv\Scripts\python.exe" py -3.12 -m venv .venv
if errorlevel 1 exit /b 1
.venv\Scripts\python.exe -m pip install -r "%REQ%"
if errorlevel 1 exit /b 1
:model
if not exist "models\gemma-3-270m\model.safetensors" .venv\Scripts\python.exe pack.py download
if errorlevel 1 exit /b 1
.venv\Scripts\python.exe pack.py mixed
