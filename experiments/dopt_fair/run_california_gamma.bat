@echo off
rem California Housing Gamma study (paper appendix).
rem Usage: run_california_gamma.bat [TIME_LIMIT_SECONDS]. The settings below reproduce the paper; override any of them by setting
rem an environment variable of the same name. Set PYTHON if python is not on PATH.
setlocal
set "TL=%~1"
if "%TL%"=="" set "TL=300"
if "%SPLITS%"=="" set "SPLITS=5"
if "%P%"=="" set "P=40"
if "%PILOT_SIZE%"=="" set "PILOT_SIZE=300"
if "%GROUPS%"=="" set "GROUPS=2"
if "%CARD_KS%"=="" set "CARD_KS=16,20,24,28,32"
if "%BFRACS%"=="" set "BFRACS=0.15,0.25,0.35"
if "%CAP_REGIMES%"=="" set "CAP_REGIMES=balanced,skewed"
if "%OUT%"=="" set "OUT=california_gamma.csv"
set "OMP_NUM_THREADS=1"
set "MKL_NUM_THREADS=1"
set "OPENBLAS_NUM_THREADS=1"
if "%PYTHON%"=="" set "PYTHON=python"
pushd "%~dp0"
"%PYTHON%" run_california_gamma.py ^
  --splits "%SPLITS%" ^
  --p "%P%" ^
  --pilot-size "%PILOT_SIZE%" ^
  --groups "%GROUPS%" ^
  --card-ks "%CARD_KS%" ^
  --budget-fracs "%BFRACS%" ^
  --cap-regimes "%CAP_REGIMES%" ^
  --time-limit %TL% ^
  --out "%OUT%"
set "RC=%ERRORLEVEL%"
popd
endlocal & exit /b %RC%
