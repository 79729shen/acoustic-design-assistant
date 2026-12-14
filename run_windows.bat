@echo off
setlocal
cd /d "%~dp0"
title Acoustic Design Assistant

rem Keep pip temp files on this drive (C: may be short of space)
if not exist ".tmp" mkdir ".tmp"
set "TMP=%~dp0.tmp"
set "TEMP=%~dp0.tmp"

set "PY="
if exist "D:\anaconda3\python.exe" set "PY=D:\anaconda3\python.exe"
if not defined PY (where py >nul 2>nul && set "PY=py -3")
if not defined PY (where python >nul 2>nul && set "PY=python")
if not defined PY (
  echo [ERROR] Python 3.10+ not found. Please install Python or Anaconda first.
  pause
  exit /b 1
)

if not exist ".venv\Scripts\python.exe" (
  echo [1/3] Creating virtual environment .venv ...
  %PY% -m venv .venv
  if errorlevel 1 (
    echo [ERROR] Failed to create the virtual environment.
    pause
    exit /b 1
  )
)

echo [2/3] Installing packages (first run takes a few minutes) ...
".venv\Scripts\python.exe" -m pip install --disable-pip-version-check --no-cache-dir -q -r requirements.txt
if errorlevel 1 (
  echo [ERROR] pip install failed. Check your internet connection.
  pause
  exit /b 1
)

if not exist ".env" copy ".env.example" ".env" >nul

echo [3/3] Starting server at http://localhost:8000  (press Ctrl+C to stop)
start "" "http://localhost:8000"
".venv\Scripts\python.exe" -m uvicorn app.main:app --host 127.0.0.1 --port 8000
pause
