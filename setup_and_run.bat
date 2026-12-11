@echo off
setlocal
cd /d "%~dp0"

if "%~1"=="--install" (
    powershell -ExecutionPolicy Bypass -File "%~dp0install.ps1"
    exit /b %ERRORLEVEL%
)

set "PYTHON_EXE="
if exist "%~dp0.venv\Scripts\python.exe" (
    set "PYTHON_EXE=%~dp0.venv\Scripts\python.exe"
) else (
    where py >nul 2>&1
    if %ERRORLEVEL%==0 (
        set "PYTHON_EXE=py -3"
    ) else (
        set "PYTHON_EXE=python"
    )
)

if "%~1"=="--check" (
    echo [QD Single-Photon Finder] Running environment and driver check...
    %PYTHON_EXE% check_environment.py
    exit /b %ERRORLEVEL%
)

if "%~1"=="--check-hw" (
    echo [QD Single-Photon Finder] Running environment + read-only hardware probe...
    %PYTHON_EXE% check_environment.py --probe-hw
    exit /b %ERRORLEVEL%
)

if "%~1"=="--test" (
    echo [QD Single-Photon Finder] Running full pytest suite...
    set "QT_QPA_PLATFORM=offscreen"
    %PYTHON_EXE% -m pytest -v
    exit /b %ERRORLEVEL%
)

if "%~1"=="--sim" (
    echo [QD Single-Photon Finder] Launching GUI in simulation mode...
    %PYTHON_EXE% gui.py --sim
    exit /b %ERRORLEVEL%
)

if "%~1"=="--cli" (
    echo [QD Single-Photon Finder] Running headless CLI simulation pipeline...
    %PYTHON_EXE% main.py --sim --no-dispense --output demo_session
    exit /b %ERRORLEVEL%
)

echo [QD Single-Photon Finder] Launching GUI...
%PYTHON_EXE% gui.py %*
exit /b %ERRORLEVEL%
