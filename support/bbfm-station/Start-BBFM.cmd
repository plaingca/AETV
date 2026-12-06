@echo off
setlocal
if not exist "%~dp0BBFM-Station.exe" (
    echo Extract the complete BBFM Station ZIP to a folder before starting the app.
    pause
    exit /b 1
)
start "" /wait "%~dp0BBFM-Station.exe" %*
if errorlevel 1 (
    echo BBFM Station could not start. Keep the EXE and _internal folder together.
    pause
    exit /b 1
)
exit /b 0
