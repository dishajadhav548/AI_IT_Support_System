@echo off
title AI-Based Intelligent IT Support Ticket Management System
color 0A

echo =======================================================================
echo     AI-Based Intelligent IT Support Ticket Management System
echo           Machine Learning & NLP - MCA Capstone Project
echo =======================================================================
echo.
echo [*] Checking Python environment...
python --version
if %errorlevel% neq 0 (
    echo [-] Python is not found on PATH. Please ensure Python is installed.
    pause
    exit /b 1
)

echo [*] Initializing database and pre-trained models...
python -c "from database.database import init_db, seed_default_users; from database.seed_sample_tickets import seed_sample_tickets; init_db(); seed_default_users(); seed_sample_tickets()"

echo.
echo [*] Launching Flask Web Application...
echo [*] Server URL: http://127.0.0.1:5000
echo.
echo [*] Opening application in your default web browser in 3 seconds...
start "" http://127.0.0.1:5000

echo.
echo =======================================================================
echo                 FLASK APPLICATION SERVER IS RUNNING
echo            Press Ctrl+C in this window to stop the server
echo =======================================================================
echo.
python app.py
pause
