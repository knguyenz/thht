@echo off
setlocal
cd /d "%~dp0"
chcp 65001 >nul
if not exist ".venv\Scripts\python.exe" (
    echo Run CAI_DAT.cmd first.
    pause
    exit /b 1
)
".venv\Scripts\python.exe" run_demo.py demo1 --payloads 2048 --rates 1/2 --blocks 200 --snrs 0 0.25 0.5 0.75 1 1.25 1.5 1.75 2 --seed 20261126 --output results\demo1
if errorlevel 1 goto failure
".venv\Scripts\python.exe" plot_slide11.py
if errorlevel 1 goto failure
echo Open results\demo1\slide11_BER_BLER.png for the slide 11 comparison.
pause
exit /b 0
:failure
echo Demo failed. Read the error above.
pause
exit /b 1
