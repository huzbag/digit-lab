@echo off
cd /d "%~dp0"
echo Opening Digit Lab. Keep this window open.
runtime\python.exe -I -B digit_lab.py
if errorlevel 1 pause
