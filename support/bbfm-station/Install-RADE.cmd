@echo off
rem Open RADE mode. Station downloads the LMR60 model on first use.
call "%~dp0Start-BBFM.cmd" --mode rade %*
exit /b %errorlevel%
