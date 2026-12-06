@echo off
rem Compatibility shortcut for earlier station kits. The portable app is ready to run.
call "%~dp0Start-BBFM.cmd" %*
exit /b %errorlevel%
