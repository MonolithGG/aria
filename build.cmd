@echo off
setlocal
cd /d "%~dp0"
set "DUNA_ROOT=..\duna"
if exist "..\out\duna.lib" set "DUNA_ROOT=.."
if not exist "%DUNA_ROOT%\out\duna.lib" call "%DUNA_ROOT%\build.cmd"
if errorlevel 1 exit /b 1
python tools\shaders.py
if errorlevel 1 exit /b 1
if defined VSCMD_VER goto compile
for /f "usebackq delims=" %%i in (`"%ProgramFiles(x86)%\Microsoft Visual Studio\Installer\vswhere.exe" -latest -products * -requires Microsoft.VisualStudio.Component.VC.Tools.x86.x64 -property installationPath`) do set "VS=%%i"
call "%VS%\VC\Auxiliary\Build\vcvars64.bat" >nul
if errorlevel 1 exit /b 1
:compile
if not exist build mkdir build
cl /nologo /std:c++20 /EHsc /O2 /MD /W4 /utf-8 /I"%DUNA_ROOT%\include" /Fobuild\aria.obj engine\main.cpp "%DUNA_ROOT%\out\duna.lib" /Febin\aria.exe
if errorlevel 1 exit /b 1
if not exist .venv\Scripts\python.exe goto missing
if not exist models\gemma-3-270m\model.safetensors goto missing
.venv\Scripts\python.exe aria.py --mode mixed --bench 3 --tokens 65
exit /b %errorlevel%
:missing
echo Benchmark pending. Run preparar.cmd to install dependencies and download models.
exit /b 0
