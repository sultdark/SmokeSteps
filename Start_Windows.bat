@echo off
setlocal
cd /d "%~dp0"
if not exist ".venv\Scripts\python.exe" (
  echo Run Setup_Windows.bat once before starting the app.
  pause
  exit /b 1
)
.venv\Scripts\python.exe app.py
if errorlevel 1 (
  echo The app closed with an error. Read the message above.
  pause
)
