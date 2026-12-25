@echo off
setlocal
chcp 65001 >nul
cd /d "%~dp0"

set "MODE=%~1"
set "EXTRA_ARGS="
if not "%~1"=="" call :collect_extra %*

if /I "%MODE%"=="--install" goto :do_install

set "PY_BIN="
set "PY_ARGS="
if exist "%~dp0.venv\Scripts\python.exe" goto :use_venv

where py >nul 2>&1
if errorlevel 1 goto :try_python
py -3 -c "import sys; raise SystemExit(0 if sys.version_info>=(3,10) else 1)" >nul 2>&1
if errorlevel 1 goto :try_python
set "PY_BIN=py"
set "PY_ARGS=-3"
goto :py_ready

:use_venv
set "PY_BIN=%~dp0.venv\Scripts\python.exe"
goto :py_ready

:try_python
where python >nul 2>&1
if errorlevel 1 goto :no_python
python -c "import sys; raise SystemExit(0 if sys.version_info>=(3,10) else 1)" >nul 2>&1
if errorlevel 1 goto :no_python
set "PY_BIN=python"
goto :py_ready

:no_python
echo [ERROR] Python 3.10+ not found. Run setup_and_run.bat --install or install Python 3.10+ (64-bit).
exit /b 1

:do_install
powershell -ExecutionPolicy Bypass -File "%~dp0install.ps1" %EXTRA_ARGS%
exit /b %ERRORLEVEL%

:py_ready
if /I "%MODE%"=="--check" goto :do_check
if /I "%MODE%"=="--check-hw" goto :do_check_hw
if /I "%MODE%"=="--test" goto :do_test
if /I "%MODE%"=="--sim" goto :do_sim
if /I "%MODE%"=="--cli" goto :do_cli

echo [QD Single-Photon Finder] Launching GUI...
"%PY_BIN%" %PY_ARGS% gui.py %*
exit /b %ERRORLEVEL%

:do_check
echo [QD Single-Photon Finder] Running environment and driver check...
"%PY_BIN%" %PY_ARGS% check_environment.py %EXTRA_ARGS%
exit /b %ERRORLEVEL%

:do_check_hw
echo [QD Single-Photon Finder] Running environment + read-only hardware probe...
"%PY_BIN%" %PY_ARGS% check_environment.py --probe-hw %EXTRA_ARGS%
exit /b %ERRORLEVEL%

:do_test
echo [QD Single-Photon Finder] Running full pytest suite...
set "QT_QPA_PLATFORM=offscreen"
"%PY_BIN%" %PY_ARGS% -m pytest -v %EXTRA_ARGS%
exit /b %ERRORLEVEL%

:do_sim
echo [QD Single-Photon Finder] Launching GUI in simulation mode...
"%PY_BIN%" %PY_ARGS% gui.py --sim %EXTRA_ARGS%
exit /b %ERRORLEVEL%

:do_cli
echo [QD Single-Photon Finder] Running headless CLI simulation pipeline...
"%PY_BIN%" %PY_ARGS% main.py --sim --no-dispense --output demo_session %EXTRA_ARGS%
exit /b %ERRORLEVEL%

:collect_extra
shift
:collect_loop
if "%~1"=="" goto :eof
set "EXTRA_ARGS=%EXTRA_ARGS% %1"
shift
goto :collect_loop
