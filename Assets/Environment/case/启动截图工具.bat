@echo off
cd /d "%~dp0"
start "ScreenCapture" "%~dp0.venv\Scripts\pythonw.exe" "%~dp0screen_capture.py"
echo Screen capture tool started in background (tray icon).
echo In game: F9 = JXL, F10 = AVIF
echo Output dir: %~dp0
timeout /t 3 >nul
