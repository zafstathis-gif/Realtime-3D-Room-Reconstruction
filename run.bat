@echo off
setlocal
cd /d "%~dp0"

set VENV=.venv

if not exist "%VENV%" (
    echo Creating virtual environment...
    python -m venv "%VENV%"
    if errorlevel 1 goto :error
    echo Installing dependencies...
    "%VENV%\Scripts\python.exe" -m pip install --upgrade pip -q
    "%VENV%\Scripts\pip.exe" install -r requirements.txt
    if errorlevel 1 goto :error
    echo Setup complete.
)

"%VENV%\Scripts\python.exe" main.py
exit /b %errorlevel%

:error
echo Setup failed.
exit /b 1
