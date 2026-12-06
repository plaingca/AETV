@echo off
rem Both the RADE runtime and its LMR60 model are included in this kit.
call "%~dp0Start-BBFM.cmd" --mode rade %*
exit /b %errorlevel%
