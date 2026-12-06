@echo off
rem Build the three solvers and the three CBF generators (for SCIP-SDP) into the folders the drivers expect.
rem Needs MinGW-w64 g++ on PATH (C++17).
setlocal
cd /d "%~dp0"
where g++ >nul 2>nul || (echo g++ not found on PATH & exit /b 1)
call :build solver\dopt\src\main.cpp       experiments\dopt\doptimal_bnb.exe || exit /b 1
call :build solver\dopt\dopt2cbf.cpp       experiments\dopt\scipsdp\dopt2cbf.exe || exit /b 1
call :build solver\dopt_knap\src\main.cpp  experiments\dopt_knap\knap_dopt.exe || exit /b 1
call :build solver\dopt_knap\knap2cbf.cpp  experiments\dopt_knap\knap2cbf.exe || exit /b 1
call :build solver\dopt_fair\src\main.cpp  experiments\dopt_fair\fair_dopt.exe || exit /b 1
call :build solver\dopt_fair\fair2cbf.cpp  experiments\dopt_fair\fair2cbf.exe || exit /b 1
echo done
exit /b 0
:build
echo building %2
if not exist "%~dp2" mkdir "%~dp2"
g++ -O2 -std=c++17 -static "%~1" -o "%~2"
exit /b %ERRORLEVEL%
