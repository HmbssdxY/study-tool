@echo off
rem 启动移动端 Web 版（手机浏览器访问），保留控制台以显示访问地址
chcp 65001 >nul
cd /d "%~dp0"
where python >nul 2>nul
if %errorlevel%==0 (
    python web_app.py
) else (
    "C:\Users\23745\AppData\Local\Programs\Python\Python313\python.exe" web_app.py
)
pause
