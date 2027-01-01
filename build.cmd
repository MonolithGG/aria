@echo off
setlocal
cd /d "%~dp0.."
if not exist out\duna.lib call build.cmd
if errorlevel 1 exit /b 1
python aria\tools\shaders.py
if errorlevel 1 exit /b 1
if defined VSCMD_VER goto compile
for /f "usebackq delims=" %%i in (`"%ProgramFiles(x86)%\Microsoft Visual Studio\Installer\vswhere.exe" -latest -products * -requires Microsoft.VisualStudio.Component.VC.Tools.x86.x64 -property installationPath`) do set "VS=%%i"
call "%VS%\VC\Auxiliary\Build\vcvars64.bat" >nul
if errorlevel 1 exit /b 1
:compile
cl /nologo /std:c++20 /EHsc /O2 /MD /W4 /utf-8 /Iinclude /Fobuild/aria.obj aria/engine.cpp out/duna.lib /Fearia/bin/aria.exe
if errorlevel 1 exit /b 1
if not exist .venv\Scripts\python.exe goto missing
if not exist models\gemma-3-270m\model.safetensors goto missing
.venv\Scripts\python.exe aria\aria.py --mode mixed --bench 3 --tokens 65
exit /b %errorlevel%
:missing
echo Benchmark pendente. Execute preparar.cmd para instalar as dependencias e o modelo.
exit /b 0
