@echo off
setlocal EnableExtensions

set "PROJECT_ROOT=%~dp0"
if "%PROJECT_ROOT:~-1%"=="\" set "PROJECT_ROOT=%PROJECT_ROOT:~0,-1%"
cd /d "%PROJECT_ROOT%"

set "VENV_PY=%PROJECT_ROOT%\.venv\Scripts\python.exe"
set "WAIT_SCRIPT=%PROJECT_ROOT%\scripts\wait_for_server.py"
set "API_HOST=127.0.0.1"
set "API_PORT=8000"
set "GUI_HOST=127.0.0.1"
set "GUI_PORT=7860"
set "API_URL=http://%API_HOST%:%API_PORT%"
set "GUI_URL=http://%GUI_HOST%:%GUI_PORT%"

echo ============================================================================
echo   English Sentiment Analysis - Application Launcher
echo ============================================================================
echo Project Folder : %PROJECT_ROOT%

if not exist "%VENV_PY%" (
    echo [ERROR] Existing virtual environment not found at "%VENV_PY%".
    echo Please restore or configure .venv before running this launcher.
    exit /b 1
)

set "SSLKEYLOGFILE="

"%VENV_PY%" "%WAIT_SCRIPT%" check-port %API_HOST% %API_PORT%
if %ERRORLEVEL% EQU 0 (
    echo [API] FastAPI is already running on %API_URL% ^(skipping duplicate start^).
) else (
    echo [API] Starting FastAPI backend on %API_URL% ...
    start "SentimentAPI-%API_PORT%" /D "%PROJECT_ROOT%" /MIN "%VENV_PY%" -m uvicorn api.app:app --host %API_HOST% --port %API_PORT%
)

echo [API] Waiting for %API_URL%/health ...
"%VENV_PY%" "%WAIT_SCRIPT%" wait-http "%API_URL%/health" 60
if errorlevel 1 (
    echo [ERROR] FastAPI backend did not respond at %API_URL%/health within 60 seconds.
    exit /b 1
)
echo [API] Backend ready at %API_URL%

"%VENV_PY%" "%WAIT_SCRIPT%" check-port %GUI_HOST% %GUI_PORT%
if %ERRORLEVEL% EQU 0 (
    echo [GUI] Gradio GUI is already running on %GUI_URL% ^(skipping duplicate start^).
) else (
    echo [GUI] Starting Gradio GUI on %GUI_URL% ...
    start "SentimentGUI-%GUI_PORT%" /D "%PROJECT_ROOT%" /MIN "%VENV_PY%" -m gui.app --host %GUI_HOST% --port %GUI_PORT% --api-url %API_URL%
)

echo [GUI] Waiting for %GUI_URL% ...
"%VENV_PY%" "%WAIT_SCRIPT%" wait-http "%GUI_URL%/" 60
if errorlevel 1 (
    echo [ERROR] Gradio GUI did not respond at %GUI_URL% within 60 seconds.
    exit /b 1
)

echo.
echo ============================================================================
echo   Application Ready!
echo   GUI URL     : %GUI_URL%
echo   API URL     : %API_URL%
echo   Swagger UI  : %API_URL%/docs
echo   Stop Script : %PROJECT_ROOT%\Stop_GUI.bat
echo ============================================================================
if /I not "%~1"=="--no-browser" (
    echo Opening %GUI_URL% in your default browser...
    start "" "%GUI_URL%"
)
exit /b 0
