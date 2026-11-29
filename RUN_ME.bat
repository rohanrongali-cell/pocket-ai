@echo off
setlocal EnableExtensions
cd /d "%~dp0"
title Pocket AI - training on your GPU
set PYTHONUTF8=1
set PYTHONUNBUFFERED=1
set HF_HUB_DISABLE_SYMLINKS_WARNING=1

echo ==========================================================
echo   Pocket AI - training + benchmark on your GPU
echo   Takes roughly 1-3 hours. Leave this window open.
echo   Progress is saved; if it stops, just run this again.
echo ==========================================================
echo.

set "PY="
for %%V in (3.13 3.12 3.11 3.14 3.10) do (
  if not defined PY (
    py -%%V -c "import sys" >nul 2>&1 && set "PY=py -%%V"
  )
)
if not defined PY (
  python -c "import sys; sys.exit(0 if (3,10) <= sys.version_info[:2] <= (3,14) else 1)" >nul 2>&1 && set "PY=python"
)
if not defined PY (
  echo Python 3.10 - 3.14 was not found on this PC.
  echo Install Python 3.13 from https://www.python.org/downloads/
  echo During install, tick "Add python.exe to PATH". Then double-click RUN_ME.bat again.
  echo.
  pause
  exit /b 1
)
echo Using: %PY%

if not exist ".venv\Scripts\python.exe" (
  echo Creating a private Python environment in .venv ...
  %PY% -m venv .venv
  if errorlevel 1 goto :fail
)

".venv\Scripts\python.exe" tools\run_all.py
if errorlevel 1 goto :fail

echo.
echo ==========================================================
echo   ALL DONE. Go back to Claude and say "done".
echo ==========================================================
pause
exit /b 0

:fail
echo.
echo ==========================================================
echo   Something went wrong. Go back to Claude and say "failed".
echo   Claude can read results\log.txt to see what happened.
echo ==========================================================
pause
exit /b 1
