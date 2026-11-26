@echo off
rem LabGuard AI - opens the control centre in its own app window.
cd /d "%~dp0"
title LabGuard AI server

rem Python 3.12 has Streamlit installed; fall back to "python" if the py launcher is missing.
set PY=py -3.12
%PY% -c "import streamlit" 2>nul || set PY=python

rem Start the app server unless it is already running.
powershell -NoProfile -Command "try { (Invoke-WebRequest -UseBasicParsing http://localhost:8501/_stcore/health -TimeoutSec 2) | Out-Null; exit 0 } catch { exit 1 }"
if errorlevel 1 (
    start "LabGuard AI server" /min %PY% -m streamlit run dashboard\app.py
    echo Starting LabGuard AI...
    powershell -NoProfile -Command "for ($i=0; $i -lt 40; $i++) { try { (Invoke-WebRequest -UseBasicParsing http://localhost:8501/_stcore/health -TimeoutSec 1) | Out-Null; exit 0 } catch { Start-Sleep -Milliseconds 500 } }; exit 1"
)

rem Open as a standalone app window (Edge app mode); fall back to the default browser.
start "" msedge --app=http://localhost:8501 --window-size=1400,900 2>nul || start "" http://localhost:8501
exit /b 0
