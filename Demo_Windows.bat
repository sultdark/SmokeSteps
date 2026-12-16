@echo off
setlocal
cd /d "%~dp0"
if not exist ".venv\Scripts\python.exe" (
  echo Run Setup_Windows.bat once first.
  pause
  exit /b 1
)
.venv\Scripts\python.exe app.py --demo
if errorlevel 1 pause
