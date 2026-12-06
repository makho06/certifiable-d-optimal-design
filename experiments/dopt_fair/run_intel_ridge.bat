@echo off
rem Intel Berkeley ridge study (paper Table 3, Intel rows). (Knap) runs use 600 s; quota runs finish far sooner.
rem Usage: run_intel_ridge.bat [TIME_LIMIT_SECONDS]. The settings below reproduce the paper; override any of them by setting
rem an environment variable of the same name. Set PYTHON if python is not on PATH.
setlocal
set "TL=%~1"
if "%TL%"=="" set "TL=600"
if "%VARIABLES%"=="" set "VARIABLES=temperature,humidity"
if "%SPLITS%"=="" set "SPLITS=5"
if "%DIM%"=="" set "DIM=12"
if "%GROUPS%"=="" set "GROUPS=6"
if "%CARD_KS%"=="" set "CARD_KS=12,18,24,30,36"
if "%BFRACS%"=="" set "BFRACS=0.15,0.25,0.35"
if "%CAP_REGIMES%"=="" set "CAP_REGIMES=balanced,skewed"
if "%OUT%"=="" set "OUT=intel_ridge.csv"
set "OMP_NUM_THREADS=1"
set "MKL_NUM_THREADS=1"
set "OPENBLAS_NUM_THREADS=1"
if "%PYTHON%"=="" set "PYTHON=python"
pushd "%~dp0"
"%PYTHON%" run_intel_ridge.py ^
  --variables "%VARIABLES%" ^
  --splits "%SPLITS%" ^
  --dim "%DIM%" ^
  --groups "%GROUPS%" ^
  --card-ks "%CARD_KS%" ^
  --budget-fracs "%BFRACS%" ^
  --cap-regimes "%CAP_REGIMES%" ^
  --time-limit %TL% ^
  --out "%OUT%"
set "RC=%ERRORLEVEL%"
popd
endlocal & exit /b %RC%
