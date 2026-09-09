@echo off
title Wildfire AI - Testing Forest Dataset
color 0A
cd /d "D:\wildfire-detection"
echo ======================================================================
echo    AERO-FIRE // Tactical Early Wildfire AI Platform Verification
echo ======================================================================
echo.
echo Running comprehensive test across all images and videos in D:\Downloads\forest...
echo.
"D:\wildfire-detection\.venv\Scripts\python.exe" "C:\Users\YourOwner\.gemini\antigravity-ide\brain\0fdb4b48-1824-4efd-9ca3-856967ad6748\scratch\test_all_forest_images.py"
echo.
echo ======================================================================
echo  Test complete! Press any key to exit.
echo ======================================================================
pause >nul
