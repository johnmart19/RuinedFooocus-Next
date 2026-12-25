@echo off
rem Finds what RuinedFooocus needs and offers to install what is missing (with winget).
rem   install_prerequisites.bat           Python, Node.js and Git
rem   install_prerequisites.bat desktop   also Rust and the Visual Studio C++ Build Tools
rem   install_prerequisites.bat check     only report what is missing
setlocal
cd /d "%~dp0"
set "RF_PREREQ_PROFILE=run"
set "RF_PREREQ_CHECK="
:args
if "%~1"=="" goto run
if /i "%~1"=="desktop" set "RF_PREREQ_PROFILE=desktop"
if /i "%~1"=="check" set "RF_PREREQ_CHECK=-Check"
if /i "%~1"=="-check" set "RF_PREREQ_CHECK=-Check"
shift
goto args
:run
powershell -NoProfile -ExecutionPolicy Bypass -File "%~dp0ruinedfooocus\packaging\install_prerequisites.ps1" -Target %RF_PREREQ_PROFILE% %RF_PREREQ_CHECK%
set "RF_PREREQ_EXIT=%errorlevel%"
if not defined RF_PREREQ_CHECK pause
exit /b %RF_PREREQ_EXIT%
