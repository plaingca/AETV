@echo off
setlocal
cd /d "%~dp0"
if not exist ".venv\Scripts\python.exe" (
    echo Run Install-BBFM.cmd first.
    pause
    exit /b 1
)
".venv\Scripts\python.exe" -m pip install torch --index-url https://download.pytorch.org/whl/cpu || goto fail
".venv\Scripts\python.exe" -m pip install matplotlib || goto fail
echo RADE dependencies installed. Select the downloaded RADE model folder in Setup.
pause
exit /b 0
:fail
pause
exit /b 1
