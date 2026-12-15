@echo off
setlocal
chcp 65001 >nul 2>&1
set "HERE=%~dp0"
set "LOG=%HERE%llama-server.log"
set "ERR=%HERE%llama-start.err"
set "PYEXE="
set "PYEXE_TRY="

if exist "%HERE%python-exe.txt" for /f "usebackq tokens=*" %%P in ("%HERE%python-exe.txt") do if not defined PYEXE set "PYEXE=%%~P"
if defined PYEXE if not exist "%PYEXE%" set "PYEXE="
if defined PYEXE if exist "%PYEXE%\" set "PYEXE="
if not defined PYEXE for /f "usebackq delims=" %%P in (`where python 2^>nul`) do if not defined PYEXE call :try_py "%%P"
if not defined PYEXE (
    echo ERROR: Python was not found in python-exe.txt or PATH.> "%LOG%"
    exit /b 1
)

rem Delegates to llm-add --server start (instance-isolated, syncs models, writes PID state and log)
"%PYEXE%" "%HERE%llm-add.py" --server start > "%ERR%" 2>&1
set "RC=%ERRORLEVEL%"
if not "%RC%"=="0" (
    if exist "%ERR%" (
        if not exist "%LOG%" (
            copy /y "%ERR%" "%LOG%" >nul 2>&1
        ) else (
            echo.>> "%LOG%" 2>nul
            echo --- launcher output --->> "%LOG%" 2>nul
            type "%ERR%" >> "%LOG%" 2>nul
        )
    )
)
if exist "%ERR%" del /f /q "%ERR%" >nul 2>&1
exit /b %RC%

:try_py
set "PYEXE_TRY=%~1"
if not defined PYEXE_TRY exit /b 0
if /i not "%PYEXE_TRY:\WindowsApps\=%"=="%PYEXE_TRY%" goto try_py_done
if exist "%PYEXE_TRY%" if not exist "%PYEXE_TRY%\" set "PYEXE=%PYEXE_TRY%"
:try_py_done
set "PYEXE_TRY="
exit /b 0
