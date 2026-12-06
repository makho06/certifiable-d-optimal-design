@echo off
rem Partition-matroid experiments on the small synthetic instances (Table 1, (Mat) row).
rem One k-means partition of the candidates serves as both the maximin objective groups and the matroid strata.
rem Each instance is run under V1 (maximin + cardinality), V2 (plain log-det + quotas) and V3 (maximin + quotas),
rem with the exact B&B, the matching greedy and random designs, for balanced and skewed quotas.
rem Writes ..\results\grouped_synth_small_{balanced,skewed}.csv; Table 1 uses the V2 rows.
rem Usage: run_grouped_synth.bat [G] [TIME_LIMIT]        (defaults 4, 120). Set PYTHON if python is not on PATH.
setlocal
set "DIR=%~dp0"
set "PY=%PYTHON%"
if "%PY%"=="" set "PY=python"
set "OMP_NUM_THREADS=1"
set "G=%~1"
if "%G%"=="" set "G=4"
set "TL=%~2"
if "%TL%"=="" set "TL=120"
set "INST=%DIR%..\dopt\instances"
set "RES=%DIR%..\results"
if not exist "%RES%" mkdir "%RES%"
for %%R in (balanced skewed) do (
  echo [small %%R] ...
  "%PY%" "%DIR%grouped_synth.py" --instances "%INST%\small\*_s*.txt" --G %G% --k 12 --r 4 ^
     --cap-regime %%R --normalized --time-limit %TL% --out "%RES%\grouped_synth_small_%%R.csv"
)
endlocal
