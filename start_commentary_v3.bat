@echo off
setlocal

REM AI Commentator v3.0
REM start_commentary_v3.bat
REM
REM Purpose:
REM   Start the v3.0 pipeline from Windows with a local virtual environment.
REM
REM Usage:
REM   Double-click this file or run from PowerShell/CMD.
REM
REM Optional arguments are passed through to main.py:
REM   start_commentary_v3.bat --health-only
REM   start_commentary_v3.bat --mock-stt --mock-tts
REM   start_commentary_v3.bat --skip-health-block

cd /d "%~dp0"

echo ============================================================
echo AI Commentator v3.0
echo Project folder: %CD%
echo ============================================================
echo.

REM Prefer local virtual environment if it exists.
if exist ".venv\Scripts\python.exe" (
    set "PYTHON_EXE=.venv\Scripts\python.exe"
) else (
    set "PYTHON_EXE=python"
)

REM Create venv if missing.
if not exist ".venv\Scripts\python.exe" (
    echo [SETUP] No .venv found. Creating local virtual environment...
    python -m venv .venv
    if errorlevel 1 (
        echo [ERROR] Failed to create virtual environment.
        echo Make sure Python 3.10+ is installed and available as python.
        pause
        exit /b 1
    )
    set "PYTHON_EXE=.venv\Scripts\python.exe"
)

REM Upgrade pip lightly.
echo [SETUP] Checking pip...
"%PYTHON_EXE%" -m pip install --upgrade pip
if errorlevel 1 (
    echo [WARN] Pip upgrade failed. Continuing anyway...
)

REM Install requirements.
echo [SETUP] Installing/updating requirements...
"%PYTHON_EXE%" -m pip install -r requirements.txt
if errorlevel 1 (
    echo [ERROR] Failed to install requirements.
    pause
    exit /b 1
)

echo.
echo [START] Launching AI Commentator v3.0...
echo.
"%PYTHON_EXE%" main.py %*

set "EXIT_CODE=%ERRORLEVEL%"
echo.
echo ============================================================
echo AI Commentator v3.0 exited with code %EXIT_CODE%
echo ============================================================

pause
exit /b %EXIT_CODE%
