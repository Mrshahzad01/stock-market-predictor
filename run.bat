@echo off
setlocal
echo ============================================
echo   The Market Sentinel - Starting Server
echo ============================================

set "PYTHON_CMD=python"
for /d %%D in ("%LOCALAPPDATA%\Programs\Python\Python*") do (
    if exist "%%D\python.exe" set "PYTHON_CMD=%%D\python.exe"
)

cd backend
"%PYTHON_CMD%" -m pip install -r requirements.txt
echo.
echo Stopping any old server running on port 8000...
for /f "tokens=5" %%a in ('netstat -aon ^| findstr ":8000 "') do taskkill /f /pid %%a 2>nul
echo Server starting... your browser will open automatically.
echo Close this window to stop the server.
"%PYTHON_CMD%" desktop_launcher.py
pause
