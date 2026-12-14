@echo off
setlocal
cd /d "%~dp0"
title Update GitHub

where git >nul 2>nul
if errorlevel 1 (
  echo [ERROR] Git not found.
  pause
  exit /b 1
)

set "MSG=%*"
if "%MSG%"=="" set "MSG=Update project files"

git add -A
git commit -m "%MSG%"
git pull --rebase origin main
git push origin main
echo.
echo Done. GitHub Pages will redeploy in about 1-2 minutes.
pause
