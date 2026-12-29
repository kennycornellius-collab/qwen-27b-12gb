@echo off
rem Finds Visual Studio (or its Build Tools) and sets up the C++ compiler.
set "VSW=%ProgramFiles(x86)%\Microsoft Visual Studio\Installer\vswhere.exe"
if not exist "%VSW%" goto :none
set "VSDIR="
for /f "usebackq delims=" %%i in (`"%VSW%" -latest -products * -requires Microsoft.VisualStudio.Component.VC.Tools.x86.x64 -property installationPath`) do set "VSDIR=%%i"
if not defined VSDIR goto :none
call "%VSDIR%\VC\Auxiliary\Build\vcvars64.bat" >nul
exit /b %errorlevel%
:none
echo Visual Studio C++ Build Tools not found. Install them with the "Desktop development with C++" workload.
exit /b 1
