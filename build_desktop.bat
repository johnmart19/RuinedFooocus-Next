@echo off
rem Build the desktop app, its installers and the portable zip into dist\.
rem Needs Node.js, Rust and Git; see tools\build_desktop.py for details.
setlocal
cd /d "%~dp0"
set "RF_BUILD_PY="
set "RF_BUILD_PY_ARG="
if defined PYTHON set "RF_BUILD_PY=%PYTHON:"=%"
if not defined RF_BUILD_PY if exist "venv\Scripts\python.exe" set "RF_BUILD_PY=venv\Scripts\python.exe"
if not defined RF_BUILD_PY if exist "python\python.exe" set "RF_BUILD_PY=python\python.exe"
if not defined RF_BUILD_PY (
  where py >nul 2>&1 && set "RF_BUILD_PY=py" && set "RF_BUILD_PY_ARG=-3"
)
if not defined RF_BUILD_PY set "RF_BUILD_PY=python"
"%RF_BUILD_PY%" %RF_BUILD_PY_ARG% -c "import sys; sys.exit(sys.version_info < (3, 10))" >nul 2>&1
if errorlevel 1 (
  echo Python 3.10 or newer was not found. Run install_prerequisites.bat desktop to install
  echo Python, Node.js, Git, Rust and the Visual Studio C++ Build Tools.
  exit /b 1
)
"%RF_BUILD_PY%" %RF_BUILD_PY_ARG% tools\build_desktop.py %*
exit /b %errorlevel%
