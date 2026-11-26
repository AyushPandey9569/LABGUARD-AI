@echo off
rem LabGuard AI - stops cameras (saving their sessions), watchdog, notifications and the application.
cd /d "%~dp0"
py -3.12 tools\stop_all.py 2>nul || python tools\stop_all.py
timeout /t 3 >nul
