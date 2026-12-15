@echo off
setlocal
cd /d "%~dp0"
chcp 65001 >nul
if not exist ".venv\Scripts\python.exe" (
    echo Run SETUP.cmd first.
    pause
    exit /b 1
)
".venv\Scripts\python.exe" run_demo.py demo2 --gui --ebn0 2 --output results\text_demo
if errorlevel 1 goto failure
echo Results and English walkthrough: results\text_demo.
pause
exit /b 0
:failure
echo Demo failed. Read the error above.
pause
exit /b 1
