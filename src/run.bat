@echo off
setlocal enabledelayedexpansion

echo Killing existing servers...

:: Kill process using port 8000
for /f "tokens=5" %%a in ('netstat -ano ^| findstr :8000') do (
    taskkill /PID %%a /F >nul 2>&1
)

:: Kill process using port 5500
for /f "tokens=5" %%a in ('netstat -ano ^| findstr :5500') do (
    taskkill /PID %%a /F >nul 2>&1
)

echo Starting backend...
cd /d "C:\Users\kanch\Documents\landslide_detection updated\Websight Application\backend"
start cmd /k uvicorn app:app --reload

timeout /t 2 >nul

echo Starting frontend...
cd /d "C:\Users\kanch\Documents\landslide_detection updated\Websight Application\frontend"
start cmd /k python -m http.server 5500

timeout /t 1 >nul

echo Opening browser...
start http://127.0.0.1:5500/index.html

echo Done.
