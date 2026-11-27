@echo off
setlocal
cd /d "%~dp0"

echo NeuroScan local research prototype setup
echo ----------------------------------------

set "PYTHON_CMD=py -3.12"
%PYTHON_CMD% --version >nul 2>&1
if errorlevel 1 (
  set "PYTHON_CMD=python"
  python -c "import sys; raise SystemExit(0 if sys.version_info[:2] == (3, 12) else 1)" >nul 2>&1
  if errorlevel 1 (
    echo Python 3.12 was not found. Install Python 3.12 and enable the Python launcher, then run this file again.
    pause
    exit /b 1
  )
)

where npm >nul 2>&1
if errorlevel 1 (
  echo Node.js with npm was not found. Install Node.js 20 or newer, then run this file again.
  pause
  exit /b 1
)

if not exist ".venv\Scripts\python.exe" (
  echo Creating Python environment...
  %PYTHON_CMD% -m venv .venv
  if errorlevel 1 goto :failed
)

echo Installing Python packages. The first setup may take several minutes.
".venv\Scripts\python.exe" -m pip install --upgrade pip
if errorlevel 1 goto :failed
".venv\Scripts\python.exe" -m pip install -r requirements.txt
if errorlevel 1 goto :failed

echo Installing frontend packages...
call npm --prefix frontend ci
if errorlevel 1 goto :failed

echo Starting the API and web app in separate windows...
start "NeuroScan API" /D "%~dp0" "%~dp0.venv\Scripts\python.exe" -m uvicorn backend.app.main:app --host 127.0.0.1 --port 8000
start "NeuroScan Web" /D "%~dp0frontend" cmd /k npm run dev -- --host 127.0.0.1
timeout /t 3 /nobreak >nul
start "" http://127.0.0.1:5173
echo.
echo NeuroScan is opening at http://127.0.0.1:5173
echo Keep both service windows open while using the app.
exit /b 0

:failed
echo Setup failed. Check the error above, then run run.bat again.
pause
exit /b 1
