@echo off
rem Creates the Python environment, downloads llama.cpp b13758, applies the patch and builds the engine. Safe to run again.
cd /d "%~dp0"
if not exist venv\Scripts\python.exe python -m venv venv || goto :fail
venv\Scripts\python.exe -m pip install -q --disable-pip-version-check -r requirements.txt || goto :fail
venv\Scripts\python.exe scripts\setup.py %* || goto :fail
echo.
echo Done. Next step: get a model file (see README.md).
pause
exit /b 0
:fail
echo.
echo Setup stopped. The message above says why.
pause
exit /b 1
