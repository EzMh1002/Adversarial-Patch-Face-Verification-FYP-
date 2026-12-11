@echo off
REM One-click run of the whole FYP UMS experiment.
REM Double-click this file. Everything is logged to outputs\run.log, which can
REM be read while the run is still going.

cd /d "%~dp0"
if not exist outputs mkdir outputs
set "LOG=%~dp0outputs\run.log"
set "PYTHONPATH=%~dp0src"
set "PYTHONUNBUFFERED=1"

echo ==== run started %DATE% %TIME% ==== > "%LOG%"
echo Progress is written to outputs\run.log
echo.

where py >nul 2>&1
if errorlevel 1 (
  echo Python launcher "py" not found. Install Python 3.11 from python.org,
  echo tick "Add python.exe to PATH" during setup, then run this again.
  echo Python launcher "py" not found. >> "%LOG%"
  pause
  exit /b 1
)

if not exist ".venv\Scripts\python.exe" (
  echo [1/3] Creating the Python environment. Downloads torch, takes a few minutes...
  echo [1/3] creating environment >> "%LOG%"
  powershell -NoProfile -ExecutionPolicy Bypass -File "scripts\setup.ps1" >> "%LOG%" 2>&1
) else (
  echo [1/3] Environment already exists, skipping.
  echo [1/3] environment already present >> "%LOG%"
)

if not exist ".venv\Scripts\python.exe" (
  echo.
  echo Environment creation FAILED. Open outputs\run.log to see why.
  echo ENVIRONMENT CREATION FAILED >> "%LOG%"
  pause
  exit /b 1
)

echo [2/3] Checking the environment...
echo. >> "%LOG%"
echo [2/3] environment check >> "%LOG%"
".venv\Scripts\python.exe" scripts\check_environment.py >> "%LOG%" 2>&1

echo [3/3] Running the pipeline. This is the long part; leave it running.
echo. >> "%LOG%"
echo [3/3] pipeline >> "%LOG%"
".venv\Scripts\python.exe" -m fyp_ums.cli all >> "%LOG%" 2>&1
set RC=%ERRORLEVEL%

echo ==== run finished %DATE% %TIME% (exit %RC%) ==== >> "%LOG%"
echo.
if "%RC%"=="0" (
  echo Done. Results: outputs\results\final_comparison.csv
) else (
  echo The pipeline stopped with an error. Open outputs\run.log to see why.
)
pause
