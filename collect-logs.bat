@echo off
setlocal
title llm-add - Collect Logs & Diagnostics
chcp 65001 >nul

set "PYEXE="
set "PYEXE_TRY="
if exist "%~dp0python-exe.txt" for /f "usebackq tokens=*" %%P in ("%~dp0python-exe.txt") do if not defined PYEXE set "PYEXE=%%~P"
if defined PYEXE if not exist "%PYEXE%" set "PYEXE="
if defined PYEXE if exist "%PYEXE%\" set "PYEXE="
if not defined PYEXE for /f "usebackq delims=" %%P in (`where python 2^>nul`) do if not defined PYEXE call :try_py "%%P"
if not defined PYEXE (
    echo ERROR: Python was not found in python-exe.txt or PATH.
    pause
    exit /b 1
)

echo Collecting logs, config, INI, and system diagnostics...
echo.
"%PYEXE%" "%~dp0llm-add.py" --diag %*
set "RC=%ERRORLEVEL%"
echo.
if "%RC%"=="0" (
    echo Done! You can send the generated .zip file for troubleshooting.
) else (
    echo Diagnostics collection failed with exit code %RC%.
)
pause
exit /b %RC%

:try_py
set "PYEXE_TRY=%~1"
if not defined PYEXE_TRY exit /b 0
if /i not "%PYEXE_TRY:\WindowsApps\=%"=="%PYEXE_TRY%" goto try_py_done
if exist "%PYEXE_TRY%" if not exist "%PYEXE_TRY%\" set "PYEXE=%PYEXE_TRY%"
:try_py_done
set "PYEXE_TRY="
exit /b 0
