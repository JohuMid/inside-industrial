@echo off
chcp 65001 >nul
cd /d "%~dp0"
start "" ".venv\Scripts\pythonw.exe" screen_capture.py
echo 截图工具已在后台启动（托盘图标）。
echo 玩游戏时: F9 = JXL, F10 = AVIF
echo 截图保存在: D:\front_end\godot\inside-industrial\Assets\Environment\case
timeout /t 3 >nul
