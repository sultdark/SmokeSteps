@echo off
setlocal
cd /d "%~dp0"
title Smoking Monitor - First-time setup
echo Smoking Monitor - first-time setup
echo This step downloads Python packages. Normal app use is offline.
echo Requires 64-bit Python 3.12 from https://www.python.org/
echo.
py -3.12 -c "import sys; assert sys.maxsize > 2**32" >nul 2>nul
if not errorlevel 1 (
  py -3.12 -m venv .venv
  goto install
)
echo Python 3.12 64-bit was not found by the Python launcher.
echo Install Python 3.12 64-bit, including Tcl/Tk and the Python launcher.
echo Run this file again after installation.
pause
exit /b 1
:install
if not exist ".venv\Scripts\python.exe" goto failed
if exist "wheels\mediapipe-0.10.21-cp312-cp312-win_amd64.whl" (
  .venv\Scripts\python.exe -m pip install --no-index --find-links=wheels -r requirements-windows-lock.txt
) else (
  .venv\Scripts\python.exe -m pip install --disable-pip-version-check -r requirements-windows-lock.txt
)
if errorlevel 1 goto failed
.venv\Scripts\python.exe check_install.py
if errorlevel 1 goto failed
echo.
echo Setup complete. Open Start_Windows.bat to launch the app.
pause
exit /b 0
:failed
echo.
echo Setup did not finish. Copy the error above when asking for help.
pause
exit /b 1
