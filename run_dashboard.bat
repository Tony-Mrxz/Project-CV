@echo off
REM Campus Vision AI - Dashboard Launcher
cd /d "%~dp0"
echo Starting Campus Vision AI Dashboard...
if exist ".venv\Scripts\python.exe" (
    ".venv\Scripts\python.exe" -m streamlit run 4_dashboard/app.py
) else (
    streamlit run 4_dashboard/app.py
)
pause
