@echo off
chcp 65001 >nul
cd /d "%~dp0"
if not exist screen_capture.pid (
  echo 未找到 PID 文件，截图工具可能未运行。
  echo 也可直接点击托盘图标 -^> 退出。
  timeout /t 2 >nul
  exit /b
)
set /p PID=<screen_capture.pid
taskkill /f /pid %PID% >nul 2>&1
if %ERRORLEVEL%==0 (
  echo 已停止截图工具 (PID %PID%)。
) else (
  echo 进程已不在运行，清理 PID 文件。
)
del screen_capture.pid >nul 2>&1
timeout /t 2 >nul
