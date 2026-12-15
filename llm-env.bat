@echo off
rem Loads the llama settings (server path, INI, host, port, build label) from config.json into this environment.
rem Used by start-llama.bat. To change settings, use llm-add, not this file:
rem     llm-add --server use       llm-add --show-config
chcp 65001 >nul
set "LLAMA_PY="
set "LLAMA_PY_TRY="
set "LLAMA_EXE="
set "LLAMA_INI="
set "LLAMA_HOST="
set "LLAMA_PORT="
set "LLAMA_BUILD="
set "LLAMA_API_KEY_FILE="

if exist "%~dp0python-exe.txt" for /f "usebackq tokens=*" %%P in ("%~dp0python-exe.txt") do if not defined LLAMA_PY set "LLAMA_PY=%%~P"
if defined LLAMA_PY if not exist "%LLAMA_PY%" set "LLAMA_PY="
if defined LLAMA_PY if exist "%LLAMA_PY%\" set "LLAMA_PY="
if not defined LLAMA_PY for /f "usebackq delims=" %%P in (`where python 2^>nul`) do if not defined LLAMA_PY call :try_py "%%P"
if not defined LLAMA_PY (
    echo ERROR: Python was not found in python-exe.txt or PATH.
    exit /b 1
)

for /f "usebackq delims=" %%L in (`@"%LLAMA_PY%" "%~dp0llm-add.py" --print-env`) do %%L
if defined LLAMA_EXE exit /b 0
echo ERROR: could not read the llama settings.
echo Details: "%LLAMA_PY%" "%~dp0llm-add.py" --show-config
exit /b 1

:try_py
set "LLAMA_PY_TRY=%~1"
if not defined LLAMA_PY_TRY exit /b 0
if /i not "%LLAMA_PY_TRY:\WindowsApps\=%"=="%LLAMA_PY_TRY%" goto try_py_done
if exist "%LLAMA_PY_TRY%" if not exist "%LLAMA_PY_TRY%\" set "LLAMA_PY=%LLAMA_PY_TRY%"
:try_py_done
set "LLAMA_PY_TRY="
exit /b 0
