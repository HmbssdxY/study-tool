@echo off
rem Launch the study tool without a console window
cd /d "%~dp0"
where pythonw >nul 2>nul
if %errorlevel%==0 (
    start "" pythonw main.py
) else (
    start "" "C:\Users\23745\AppData\Local\Programs\Python\Python313\pythonw.exe" main.py
)
