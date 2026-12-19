@echo off
cd /d "%~dp0"
if not exist screen_capture.pid (
  echo PID file not found. Tool may not be running.
  echo Or right-click the tray icon -^> Exit.
  timeout /t 2 >nul
  exit /b
)
set /p PID=<screen_capture.pid
taskkill /f /pid %PID% >nul 2>&1
if %ERRORLEVEL%==0 (
  echo Stopped screen capture tool (PID %PID%).
) else (
  echo Process not running. Cleaning up PID file.
)
del screen_capture.pid >nul 2>&1
timeout /t 2 >nul
