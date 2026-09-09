@echo off
echo ======================================================================
echo Freeing 6.32 GB of disk space on C: Drive (Disabling Hibernation)...
echo ======================================================================
powercfg -h off
if %errorlevel% equ 0 (
    echo.
    echo [SUCCESS] Hibernation disabled! 6.32 GB has been freed on your C: drive.
) else (
    echo.
    echo [ERROR] Please right-click this file and select 'Run as administrator'.
)
echo.
pause
