@echo off
setlocal EnableExtensions

echo ============================================================================
echo   English Sentiment Analysis - Stopping Local Servers
echo ============================================================================

set "STOPPED=0"
for %%P in (8000 7860) do (
    for /f "tokens=5" %%A in ('netstat -ano -p TCP ^| findstr /R /C:":%%P .*LISTENING"') do (
        if not "%%A"=="0" (
            echo Stopping process PID %%A on port %%P ...
            taskkill /PID %%A /T /F >nul 2>&1
            if not errorlevel 1 set "STOPPED=1"
        )
    )
)

if "%STOPPED%"=="1" (
    echo Done. FastAPI ^(8000^) and/or Gradio ^(7860^) servers stopped.
) else (
    echo No active servers found listening on ports 8000 or 7860.
)
if /I not "%~1"=="--no-pause" pause
exit /b 0
