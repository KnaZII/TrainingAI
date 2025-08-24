@echo off
title AI Chat GUI Application
echo ==========================================
echo    LAUNCHING AI CHAT GUI APPLICATION
echo ==========================================
echo.

echo Installing required packages...
pip install torch-directml --quiet

echo.
echo Starting GUI application...
python ai_chat_app.py

echo.
echo Application closed.
pause
