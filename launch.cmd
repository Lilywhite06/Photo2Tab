@echo off
setlocal
pushd "%~dp0"
if not exist ".venv\Scripts\python.exe" (
    echo Photo2Tab needs its Python environment. See README.md for setup.
    pause
    popd
    exit /b 1
)
".venv\Scripts\python.exe" -B app.py
set "photo2tab_status=%errorlevel%"
if not "%photo2tab_status%"=="0" pause
popd
exit /b %photo2tab_status%
