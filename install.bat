@echo off
setlocal
title llm-add Installer
powershell -NoProfile -ExecutionPolicy Bypass -File "%~dp0install.ps1" %*
set "RC=%ERRORLEVEL%"
echo.
if not "%RC%"=="0" (
    echo Installer exited with code %RC%.
)
pause
exit /b %RC%
