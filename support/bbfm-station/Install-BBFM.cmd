@echo off
setlocal
cd /d "%~dp0"
where py >nul 2>nul || (echo Install 64-bit Python 3.12 from python.org and run this again. & pause & exit /b 1)
py -3.12 -m venv .venv || goto fail
for %%F in (aetv-*.whl) do ".venv\Scripts\python.exe" -m pip install "%%F[station]" "onnxruntime-directml>=1.20,<1.24" || goto fail
echo.
echo Setup complete. Open Start-BBFM.cmd.
pause
exit /b 0
:fail
echo BBFM Station setup failed. Review the error above.
pause
exit /b 1
