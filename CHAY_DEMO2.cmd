@echo off
setlocal
cd /d "%~dp0"
chcp 65001 >nul
if not exist ".venv\Scripts\python.exe" (
    echo Run CAI_DAT.cmd first.
    pause
    exit /b 1
)
".venv\Scripts\python.exe" run_demo.py demo2 --ebn0 2 --step --trace-check 0 --output results\demo2
if errorlevel 1 goto failure
echo Results and English walkthrough: results\demo2.
pause
exit /b 0
:failure
echo Demo failed. Read the error above.
pause
exit /b 1
