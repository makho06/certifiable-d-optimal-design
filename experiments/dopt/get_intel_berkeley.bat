@echo off
rem ===========================================================================
rem  Download the Intel Berkeley Lab sensor log (34 MB) and rewrite it as
rem  instances\real\intel_data.csv, which the Intel downstream drivers read.
rem  Needs doptimal_bnb.exe in this folder (run build.bat first) and network access.
rem
rem  Source: http://db.csail.mit.edu/labdata/labdata.html  (54 sensors, 2004).
rem ===========================================================================
setlocal
set "DIR=%~dp0"
set "EXE=%DIR%doptimal_bnb.exe"
set "REALDIR=%DIR%instances\real"
set "GZ=%REALDIR%\data.txt.gz"
set "CSV=%REALDIR%\intel_data.csv"
set "TMP=%REALDIR%\intel_data.raw.tmp"
set "URL=http://db.csail.mit.edu/labdata/data.txt.gz"

if not exist "%EXE%" (
  echo doptimal_bnb.exe not found. Build it first ^(build_msvc.bat^).
  exit /b 1
)
if not exist "%REALDIR%" mkdir "%REALDIR%"

if not exist "%CSV%" (
  if not exist "%GZ%" (
    echo Downloading Intel Berkeley Lab data ^(~34 MB compressed^)...
    powershell -ExecutionPolicy Bypass -Command "$ErrorActionPreference='Stop'; $ProgressPreference='SilentlyContinue'; [Net.ServicePointManager]::SecurityProtocol=[Net.SecurityProtocolType]'Tls12,Tls11,Tls'; Invoke-WebRequest -UseBasicParsing -Uri '%URL%' -OutFile '%GZ%'"
    if errorlevel 1 (
      echo.
      echo Download failed. Manually download %URL%
      echo and place it at %GZ%, then re-run.
      exit /b 1
    )
  )
  echo Decompressing...
  powershell -ExecutionPolicy Bypass -Command "$ErrorActionPreference='Stop'; $in=[IO.File]::OpenRead('%GZ%'); $out=[IO.File]::Create('%TMP%'); $gz=New-Object IO.Compression.GzipStream($in,[IO.Compression.CompressionMode]::Decompress); $gz.CopyTo($out); $gz.Dispose(); $out.Dispose(); $in.Dispose()"
  if errorlevel 1 ( echo Decompress failed.; exit /b 1 )
  echo Rewriting as CSV ^(header + comma-delimited^)...
  "%EXE%" --raw-to-csv "%TMP%" "%CSV%"
  if errorlevel 1 ( echo CSV rewrite failed.; del "%TMP%" 2>nul; exit /b 1 )
  del "%TMP%" 2>nul
)

echo.
echo Done: %CSV%
echo The Intel drivers (experiments\dopt_fair\run_intel_*.py) read it from here.
endlocal
