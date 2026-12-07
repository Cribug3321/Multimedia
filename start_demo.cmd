@echo off
setlocal
cd /d "%~dp0"
set "DEMO_PY=.venv\Scripts\python.exe"
if not exist "%DEMO_PY%" (
  echo Project interpreter missing. Place these files next to baseline.py and activate the project environment.
  pause
  exit /b 1
)
if not exist "baseline.py" (
  echo Move this launcher and the demo files into the project folder that contains baseline.py.
  pause
  exit /b 1
)
"%DEMO_PY%" -c "from importlib.metadata import version; assert version('streamlit') == '1.50.0'" >nul 2>&1
if errorlevel 1 (
  "%DEMO_PY%" -m pip install -r "demo\requirements.txt"
  if errorlevel 1 (
    pause
    exit /b 1
  )
)
"%DEMO_PY%" -m streamlit run "retrieval_demo.py" --server.address 127.0.0.1 --browser.gatherUsageStats false
if errorlevel 1 pause
