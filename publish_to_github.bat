@echo off
setlocal
cd /d "%~dp0"
title Publish to GitHub

where git >nul 2>nul
if errorlevel 1 (
  echo [ERROR] Git not found. Install Git for Windows first: https://git-scm.com/download/win
  pause
  exit /b 1
)

rem The CI workflow is shipped in setup\ci.yml; move it into .github\workflows
if exist "setup\ci.yml" (
  if not exist ".github\workflows" mkdir ".github\workflows"
  move /y "setup\ci.yml" ".github\workflows\ci.yml" >nul
)

if not exist ".git" (
  git init
  git branch -M main
)

git config user.name >nul 2>nul || git config user.name "Long-Xiang Shen"
git config user.email >nul 2>nul || git config user.email "79729shen@users.noreply.github.com"

git add .
git commit -m "Acoustic Design Assistant: RAG + function-calling engineering assistant"

git remote get-url origin >nul 2>nul || git remote add origin https://github.com/79729shen/acoustic-design-assistant.git
echo.
echo Pushing to GitHub (a browser window may open for sign-in) ...
git push -u origin main
echo.
echo Done. Next: GitHub repo Settings - Pages - Branch: main, folder: /docs
pause
