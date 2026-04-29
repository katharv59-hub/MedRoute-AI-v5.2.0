@echo off
echo =========================================
echo Pushing MedRoute AI v5.2.0 to GitHub
echo =========================================

REM Initialize git if needed
if not exist .git (
    echo [1/5] Initializing git repository...
    git init
) else (
    echo [1/5] Git repository already initialized.
)

echo [2/5] Staging files...
git add .

echo [3/5] Committing changes...
git commit -m "feat: complete v5.2.0 production structure, multithreading, and docs"

echo [4/5] Setting branch to main...
git branch -M main

echo [5/5] Connecting to remote repository and pushing...
git remote remove origin 2>nul
git remote add origin https://github.com/katharv59-hub/MedRoute-AI-v5.2.0.git
git push -u origin main

echo =========================================
echo Done! Check your GitHub repository.
echo =========================================
pause
