@echo off
setlocal
cd /d "%~dp0"
if not exist ".venv\Scripts\python.exe" (
    py -3.12 -m venv .venv
    if errorlevel 1 goto failure
)
".venv\Scripts\python.exe" -m pip install -r requirements-lock.txt
if errorlevel 1 goto failure
echo Setup complete. Run CHAY_DEMO1.cmd or CHAY_DEMO2.cmd.
pause
exit /b 0
:failure
echo Setup failed. Check Python 3.12 and your Internet connection.
pause
exit /b 1
