# Campus Vision AI - PowerShell Launcher
$ErrorActionPreference = "Stop"
Set-Location $PSScriptRoot

Write-Host "Starting Campus Vision AI Dashboard..." -ForegroundColor Cyan

if (Test-Path ".\.venv\Scripts\python.exe") {
    & ".\.venv\Scripts\python.exe" -m streamlit run 4_dashboard/app.py
} elseif (Get-Command streamlit -ErrorAction SilentlyContinue) {
    streamlit run 4_dashboard/app.py
} else {
    Write-Host "Error: Virtual environment not found in .venv. Please run setup first." -ForegroundColor Red
}
