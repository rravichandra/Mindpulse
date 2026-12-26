@echo off
title MindPulse AI - One-Click Launcher
cd /d "%~dp0"

echo ============================================================
echo   MindPulse AI - Starting Platform
echo ============================================================
echo.

echo [1/3] Checking and installing Python dependencies...
python -m pip install --quiet -r requirements.txt
if errorlevel 1 (
    echo [WARN] Some optional packages failed to install. Continuing with installed packages...
)

echo [2/3] Initializing database and starter records...
python init_db.py --seed
if errorlevel 1 (
    echo [ERROR] Database setup failed. Please check the error above.
    pause
    exit /b 1
)

echo [3/3] Opening browser and starting MindPulse AI server...
echo.
echo   User Portal : http://127.0.0.1:5000
echo   Admin Login : http://127.0.0.1:5000/admin/login  (admin / Admin@123)
echo   Press Ctrl+C in this window to stop the server.
echo.
start "" http://127.0.0.1:5000
python app.py
pause
