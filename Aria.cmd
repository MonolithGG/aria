@echo off
setlocal
cd /d "%~dp0"
set "PYTHONUTF8=1"
if not exist .venv\Scripts\python.exe goto setup
if not exist models\gemma-3-270m\model.safetensors if "%~1"=="" goto setup
goto start
:setup
call preparar.cmd
if errorlevel 1 goto failed
:start
.venv\Scripts\python.exe aria.py %*
if errorlevel 1 goto failed
exit /b 0
:failed
echo Nao foi possivel iniciar a Aria. Consulte README.md.
if "%~1"=="" pause
exit /b 1
