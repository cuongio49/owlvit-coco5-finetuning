@echo off
cd /d "%~dp0"
if not exist .venv\Scripts\python.exe py -3.10 -m venv .venv
if errorlevel 1 goto fail
.venv\Scripts\python.exe -m pip install --upgrade pip
if errorlevel 1 goto fail
.venv\Scripts\python.exe -m pip install torch torchvision --index-url https://download.pytorch.org/whl/cu126
if errorlevel 1 goto fail
.venv\Scripts\python.exe -m pip install -r requirements.txt
if errorlevel 1 goto fail
echo Installation complete.
pause
exit /b 0
:fail
echo Installation failed. See README.md.
pause
exit /b 1
