@echo off
title AI IT Support - Jupyter Notebook ML Pipeline
color 0B

echo =======================================================================
echo     AI-Based Intelligent IT Support Ticket Management System
echo                  Interactive Jupyter Notebook
echo =======================================================================
echo.
echo [*] Checking Python & Jupyter environment...
python --version
if %errorlevel% neq 0 (
    echo [-] Python is not found on PATH. Please ensure Python is installed.
    pause
    exit /b 1
)

echo [*] Launching Jupyter Notebook...
echo [*] Notebook file: AI_IT_Support_ML_Pipeline.ipynb
echo.
python -m notebook AI_IT_Support_ML_Pipeline.ipynb

pause
