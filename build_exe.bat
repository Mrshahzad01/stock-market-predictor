@echo off
REM ============================================================
REM  Run this on WINDOWS to build MarketSentinel.exe
REM  (PyInstaller must build on the same OS as the target .exe,
REM   so this step has to happen on your own machine.)
REM ============================================================
cd backend
pip install -r requirements.txt
pip install pyinstaller

echo.
echo Building MarketSentinel.exe ...
pyinstaller --noconfirm --onefile --name MarketSentinel ^
  --add-data "..\frontend;frontend" ^
  --hidden-import sklearn.utils._weight_vector ^
  desktop_launcher.py

echo.
echo Done. Find MarketSentinel.exe inside backend\dist\
pause
