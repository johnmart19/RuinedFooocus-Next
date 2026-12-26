@echo off
setlocal
echo Starting RuinedFooocus...
cd /d "%~dp0"

rem Launch the built Tauri desktop app directly when no CLI server flags are passed.
if "%~1"=="" (
  if exist "frontend\src-tauri\target\release\ruinedfooocus.exe" (
    start "" "frontend\src-tauri\target\release\ruinedfooocus.exe"
    exit /b 0
  )
  if exist "frontend\src-tauri\target\debug\ruinedfooocus.exe" (
    start "" "frontend\src-tauri\target\debug\ruinedfooocus.exe"
    exit /b 0
  )
)

rem Respect explicitly selected and activated environments.
if defined PYTHON goto explicit_python
if defined VIRTUAL_ENV if exist "%VIRTUAL_ENV%\Scripts\python.exe" goto active_python
rem The portable build ships its own Python; packages install into it on first start.
if exist "python\python.exe" goto portable_python
if exist "venv\Scripts\python.exe" goto local_python

rem PyTorch and ONNX Runtime publish packages for Python 3.10 to 3.14 only.
set "RF_VERSION_CHECK=import sys; sys.exit(not (3, 10) <= sys.version_info[:2] <= (3, 14))"
python -c "%RF_VERSION_CHECK%" >nul 2>&1
if not errorlevel 1 goto create_with_python
for %%V in (3.13 3.12 3.14 3.11 3.10) do (
  py -%%V -c "%RF_VERSION_CHECK%" >nul 2>&1
  if not errorlevel 1 (
    set "RF_PY_VERSION=%%V"
    goto create_with_launcher
  )
)
echo No Python that RuinedFooocus can use was found. It needs Python 3.10 to 3.14 (3.13 is a good choice).
echo Run install_prerequisites.bat to install Python, Node.js and Git, or install Python
echo from https://www.python.org/downloads/windows/ and reopen your terminal.
echo Alternatively, set PYTHON to the full path of a working Python executable.
set "RF_EXIT=1"
goto failed

:create_with_python
python -m venv venv
if errorlevel 1 goto environment_failed
goto local_python

:create_with_launcher
py -%RF_PY_VERSION% -m venv venv
if errorlevel 1 goto environment_failed
goto local_python

:explicit_python
set "RF_PYTHON=%PYTHON%"
goto run

:active_python
set "RF_PYTHON=%VIRTUAL_ENV%\Scripts\python.exe"
goto run

rem ..............
rem 22.12.2026's script goes on at this very byte after updating itself.
exit /b %errorlevel%

:portable_python
set "RF_PYTHON=%~dp0python\python.exe"
rem The bundled Python's Scripts folder is intentionally not on PATH. pip stores this
rem variable as its warn flag itself, so 0 is what turns the warning off.
set PIP_NO_WARN_SCRIPT_LOCATION=0
goto run

:local_python
set "RF_PYTHON=%~dp0venv\Scripts\python.exe"

:run
rem An update may replace this file while Python runs, so cmd reads all of this line first.
"%RF_PYTHON%" -u entry_with_update.py %* && exit /b 0 || call set "RF_EXIT=%%errorlevel%%" & goto failed

:environment_failed
echo Could not create venv. Check your Python installation and folder permissions.
set "RF_EXIT=1"

:failed
rem A double click opens a window that closes with this script: keep the text readable.
set "RF_STARTED_BY=%cmdcmdline:"=%"
if /i not "%RF_STARTED_BY:/c =%"=="%RF_STARTED_BY%" pause
exit /b %RF_EXIT%
