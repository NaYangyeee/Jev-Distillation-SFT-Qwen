@echo off
setlocal
cd /d "%~dp0"
where python >nul 2>&1
if not errorlevel 1 (
    python -X utf8 annotation_platform\server.py %*
) else (
    py -3 -X utf8 annotation_platform\server.py %*
)
if errorlevel 1 pause
