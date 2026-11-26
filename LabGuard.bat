@echo off
rem LabGuard AI - starts the application and opens it in its own window.
powershell -NoProfile -ExecutionPolicy Bypass -WindowStyle Hidden -File "%~dp0tools\start_labguard.ps1"
