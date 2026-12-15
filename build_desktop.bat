@echo off
rem Build the desktop app, its installers and the portable zip into dist\.
rem Needs Node.js, Rust and Git; see tools\build_desktop.py for details.
setlocal
cd /d "%~dp0"
set "RF_BUILD_PY="
if defined PYTHON set "RF_BUILD_PY=%PYTHON%"
if not defined RF_BUILD_PY if exist "venv\Scripts\python.exe" set "RF_BUILD_PY=venv\Scripts\python.exe"
if not defined RF_BUILD_PY if exist "python\python.exe" set "RF_BUILD_PY=python\python.exe"
if not defined RF_BUILD_PY (
  where py >nul 2>&1 && set "RF_BUILD_PY=py -3"
)
if not defined RF_BUILD_PY set "RF_BUILD_PY=python"
%RF_BUILD_PY% tools\build_desktop.py %*
exit /b %errorlevel%
