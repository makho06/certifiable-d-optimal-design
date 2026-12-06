@echo off
rem Maximin with and without quotas on candidate pools of size p drawn from the d=40 and d=60 instances
rem (experiments\dopt\instances\matroid), with per-stratum projections r in {6,12,18,24}: V1 = maximin under (Card),
rem V3 = (Mat+Maximin). Table 1 reports the V3 rows at p=60; the text compares V3 and V1 certification at p=60.
rem Per-stratum PCA with r above a stratum's rank returns arbitrary directions, so a rerun may not reproduce
rem results\probe_rp.csv exactly; experiments\matroid_ablation\instances holds the p=60 files behind the paper.
rem Writes ..\results\probe_rp.csv. Usage: run_probe_rp.bat [TIME_LIMIT] [P_LIST]   (defaults 120, 30,45,60,80)
rem Set PYTHON if python is not on PATH.
setlocal
set "DIR=%~dp0"
set "PY=%PYTHON%"
if "%PY%"=="" set "PY=python"
set "OMP_NUM_THREADS=1"
set "TL=%~1"
if "%TL%"=="" set "TL=120"
set "PLIST=%~2"
if "%PLIST%"=="" set "PLIST=30,45,60,80"
set "INST=%DIR%..\dopt\instances\matroid"
set "RES=%DIR%..\results"
if not exist "%RES%" mkdir "%RES%"
"%PY%" "%DIR%probe_rp.py" --instances "%INST%\*_d40_s1.txt,%INST%\*_d60_s1.txt" ^
   --p-list %PLIST% --r-list 6,12,18,24 --G 4 --k 12 --time-limit %TL% ^
   --out "%RES%\probe_rp.csv"
endlocal
