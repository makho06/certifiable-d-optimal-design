@echo off
rem Runs run_large_scip.ps1 with the paper's settings (see the parameters at its top). Extra arguments are passed through,
rem e.g.  run_large_scip.bat -TimeLimit 60
powershell -NoProfile -ExecutionPolicy Bypass -File "%~dp0run_large_scip.ps1" %*
exit /b %ERRORLEVEL%
