@echo off
rem Runs run_cardcost.ps1 with the paper's settings (see the parameters at its top). Extra arguments are passed through,
rem e.g.  run_cardcost.bat -TimeLimit 60
powershell -NoProfile -ExecutionPolicy Bypass -File "%~dp0run_cardcost.ps1" %*
exit /b %ERRORLEVEL%
