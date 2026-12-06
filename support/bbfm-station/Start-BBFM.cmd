@echo off
setlocal
cd /d "%~dp0"
if not exist ".venv\Scripts\aetv-bbfm-station.exe" (
    echo Run Install-BBFM.cmd first.
    pause
    exit /b 1
)
set "PATH=%~dp0runtime\rtlsdr;%PATH%"
start "" ".venv\Scripts\aetv-bbfm-station.exe"
