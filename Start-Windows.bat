@echo off
setlocal
cd /d "%~dp0"
title The Testing Grounds

where py >nul 2>nul
if %errorlevel%==0 (
    py -3 launch.py
    goto :end
)

where python >nul 2>nul
if %errorlevel%==0 (
    python launch.py
    goto :end
)

where python3 >nul 2>nul
if %errorlevel%==0 (
    python3 launch.py
    goto :end
)

echo.
echo [!] Python 3 was not found on this PC.
echo     Install Python 3 from https://www.python.org/downloads/
echo     (Check "Add Python to PATH" during install) and double-click Start-Windows.bat again.
echo.
pause
:end
