@echo off
title Wildfire AI Detection Dashboard Server
color 0A
echo ======================================================================
echo           WILDFIRE AI SPATIAL-TEMPORAL DETECTION SERVER
echo ======================================================================
echo  Engine  : YOLO11n Custom Master Model
echo  URL     : http://127.0.0.1:8000/
echo  Device  : NVIDIA GTX 1650 (CUDA 12.6) / CPU Fallback
echo ======================================================================
echo.
cd /d D:\wildfire-detection
D:\wildfire-detection\.venv\Scripts\uvicorn backend.main:app --host 127.0.0.1 --port 8000
pause
