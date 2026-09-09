"""
FastAPI Benchmark & Research Studio Endpoints
Exposes real empirical metrics, multi-scale pipeline comparisons, and Time-to-Detection (TTD) timelines.
"""

from fastapi import APIRouter, HTTPException, Query, UploadFile, File
from typing import Dict, Any, Optional
import os
import cv2
import numpy as np

from evaluation.benchmark_studio import BenchmarkStudio
from temporal.sahi_engine import SahiInferenceEngine

router = APIRouter(prefix="/api/benchmark", tags=["Research Benchmark Studio"])

# Shared Benchmark Engine instance
studio = BenchmarkStudio()


@router.get("/summary")
def get_benchmark_summary():
    """
    Returns latest cached empirical benchmark summary across 10 evaluation categories.
    """
    return studio.run_full_benchmark(max_samples_per_cat=5)


@router.post("/run")
def run_live_benchmark(max_samples: int = Query(default=10, ge=1, le=50)):
    """
    Triggers a live multi-category benchmark evaluation on local test datasets.
    """
    return studio.run_full_benchmark(max_samples_per_cat=max_samples)


@router.get("/ttd")
def analyze_time_to_detection(video_name: Optional[str] = None):
    """
    Calculates Time-To-Detection (TTD) timeline on a selected video sequence.
    """
    target_vid = None
    candidates = [
        video_name,
        "D:/Downloads/14301729_3840_2160_24fps.mp4",
        "D:/Downloads/forest video .mp4",
        "D:/Downloads/3069291-hd_1920_1080_30fps.mp4"
    ]
    for c in candidates:
        if c and os.path.exists(c):
            target_vid = c
            break

    return studio.evaluate_time_to_detection(target_vid)


@router.post("/compare")
async def compare_image_modes(file: UploadFile = File(...), conf_threshold: float = 0.25):
    """
    Runs multi-pipeline comparative inference on an uploaded image:
      1. Base YOLO (640px)
      2. YOLO + SAHI Multi-Scale Slicing
      3. Two-Stage Optical & Spatial-Temporal Evidence Verification
    """
    contents = await file.read()
    nparr = np.frombuffer(contents, np.uint8)
    image = cv2.imdecode(nparr, cv2.IMREAD_COLOR)
    if image is None:
        raise HTTPException(status_code=400, detail="Invalid image file format")

    comparison = studio.engine.sahi_engine.compare_modes(image, conf_threshold=conf_threshold)
    return comparison