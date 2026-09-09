@echo off
title Wildfire AI - Retraining with Negative Distractors
color 0E
cd /d "D:\wildfire-detection"
echo ======================================================================
echo    AERO-FIRE // Retraining Model with Negative Background Distractors
echo ======================================================================
echo.
echo Ingesting negative background samples (clouds, fog, canopy) and fine-tuning...
echo.
"D:\wildfire-detection\.venv\Scripts\python.exe" "D:\wildfire-detection\scripts\train_with_distractors.py"
echo.
echo ======================================================================
echo  Training complete! New weights saved. Press any key to exit.
echo ======================================================================
pause >nul
