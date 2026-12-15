@echo off
setlocal
title llama-server
call "%~dp0llm-env.bat" || (pause & exit /b 1)

rem Prevent duplicate launch of THIS installation
"%LLAMA_PY%" "%~dp0llm-add.py" --server is-running >nul 2>&1
if not errorlevel 1 (
    echo llama-server is already running for this installation:
    echo.
    "%LLAMA_PY%" "%~dp0llm-add.py" --server status
    echo.
    pause
    exit /b 0
)

rem Register any new .gguf found in the models folder
"%LLAMA_PY%" "%~dp0llm-add.py" --sync --quiet

title llama-server - %LLAMA_BUILD% (%LLAMA_HOST%:%LLAMA_PORT%)
echo Build : %LLAMA_BUILD%
echo Listen: http://%LLAMA_HOST%:%LLAMA_PORT%
echo.

for %%I in ("%LLAMA_EXE%") do pushd "%%~dpI"
if defined LLAMA_API_KEY_FILE goto launch_with_key
"%LLAMA_EXE%" --models-preset "%LLAMA_INI%" --models-max 1 --host %LLAMA_HOST% --port %LLAMA_PORT%
set "RC=%ERRORLEVEL%"
goto after_launch
:launch_with_key
"%LLAMA_EXE%" --models-preset "%LLAMA_INI%" --models-max 1 --host %LLAMA_HOST% --port %LLAMA_PORT% --api-key-file "%LLAMA_API_KEY_FILE%"
set "RC=%ERRORLEVEL%"
:after_launch
popd

if not "%RC%"=="0" (
    echo.
    echo llama-server exited with code %RC%.
)
pause
exit /b %RC%
