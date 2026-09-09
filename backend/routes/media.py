"""
Media Upload & Real-Time AI Vision Analysis Endpoints
Supports both single images and video files with frame-by-frame temporal inference & geolocation.
"""

from fastapi import APIRouter, UploadFile, File, Form, HTTPException
from typing import Optional, List, Dict, Any
import cv2
import numpy as np
import base64
import time
import os
import glob
import tempfile

from temporal.temporal_pipeline import TemporalWildfireEngine
from temporal.geolocation import UAVTelemetry

router = APIRouter(prefix="/api/media", tags=["AI Vision & Media Analysis"])

# Shared AI Engine instance
weights_path = "D:/wildfire-detection/runs/detect/wildfire_yolo11n_master/weights/best.pt"
ai_engine = TemporalWildfireEngine(weights_path=weights_path, conf_threshold=0.35)


@router.post("/analyze")
async def analyze_uploaded_media(
    file: UploadFile = File(...),
    confidence_threshold: float = Form(0.35),
    uav_altitude: float = Form(100.0),
    gimbal_pitch: float = Form(-45.0)
):
    """
    Accepts an uploaded image or video file, runs real-time YOLO11n early wildfire & smoke detection,
    computes 3D ground GPS raycasting, and returns annotated visual metadata.
    """
    start_t = time.time()
    contents = await file.read()
    filename = file.filename or "uploaded_media"
    is_video = any(filename.lower().endswith(ext) for ext in [".mp4", ".avi", ".mov", ".mkv", ".webm"])

    ai_engine.conf_threshold = confidence_threshold

    telemetry = UAVTelemetry(
        latitude=37.7749,
        longitude=-122.4194,
        altitude_agl=uav_altitude,
        heading_deg=45.0,
        gimbal_pitch_deg=gimbal_pitch,
        gimbal_yaw_rel_deg=0.0
    )

    if is_video:
        # Save temp video file to extract middle frame and metadata
        with tempfile.NamedTemporaryFile(delete=False, suffix=os.path.splitext(filename)[1]) as tmp:
            tmp.write(contents)
            tmp_path = tmp.name

        cap = cv2.VideoCapture(tmp_path)
        total_frames = int(cap.get(cv2.CAP_PROP_FRAME_COUNT)) or 1
        fps = cap.get(cv2.CAP_PROP_FPS) or 24.0
        width = int(cap.get(cv2.CAP_PROP_FRAME_WIDTH)) or 1920
        height = int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT)) or 1080
        duration_sec = total_frames / fps

        # Read middle representative frame
        cap.set(cv2.CAP_PROP_POS_FRAMES, min(total_frames // 3, total_frames - 1))
        ret, frame = cap.read()
        cap.release()
        try:
            os.remove(tmp_path)
        except:
            pass

        if not ret or frame is None:
            frame = np.zeros((720, 1280, 3), dtype=np.uint8)

        annotated_frame, event = ai_engine.process_frame(
            frame,
            timestamp=time.time(),
            telemetry=telemetry,
            is_single_image=False,
            conf_threshold=confidence_threshold
        )
        latency_ms = (time.time() - start_t) * 1000.0

        _, buffer = cv2.imencode(".jpg", annotated_frame, [cv2.IMWRITE_JPEG_QUALITY, 85])
        b64_image = base64.b64encode(buffer).decode("utf-8")
        data_url = f"data:image/jpeg;base64,{b64_image}"

        return {
            "filename": filename,
            "is_video": True,
            "total_frames": total_frames,
            "fps": round(fps, 1),
            "width": width,
            "height": height,
            "duration_sec": round(duration_sec, 1),
            "latency_ms": round(latency_ms, 2),
            "threat_state": event["state"],
            "state_reason": event.get("state_reason", ""),
            "top_evidence_score": event.get("top_evidence_score", 0.0),
            "top_uncertainty": event.get("top_uncertainty", 1.0),
            "plumes_count": event["tracked_plumes_count"],
            "persistent_count": event["persistent_plumes_count"],
            "plumes": event["plumes"],
            "annotated_image": data_url
        }

    else:
        # Decode single image
        nparr = np.frombuffer(contents, np.uint8)
        image = cv2.imdecode(nparr, cv2.IMREAD_COLOR)
        if image is None:
            raise HTTPException(status_code=400, detail="Invalid image file format")

        h, w = image.shape[:2]

        annotated_frame, event = ai_engine.process_frame(
            image,
            timestamp=time.time(),
            telemetry=telemetry,
            is_single_image=True,
            conf_threshold=confidence_threshold
        )
        latency_ms = (time.time() - start_t) * 1000.0

        # High-performance JPEG encoding
        _, buffer = cv2.imencode(".jpg", annotated_frame, [cv2.IMWRITE_JPEG_QUALITY, 88])
        b64_image = base64.b64encode(buffer).decode("utf-8")
        data_url = f"data:image/jpeg;base64,{b64_image}"

        _, orig_buf = cv2.imencode(".jpg", image, [cv2.IMWRITE_JPEG_QUALITY, 80])
        orig_b64 = base64.b64encode(orig_buf).decode("utf-8")
        orig_url = f"data:image/jpeg;base64,{orig_b64}"

        return {
            "filename": filename,
            "is_video": False,
            "width": w,
            "height": h,
            "latency_ms": round(latency_ms, 2),
            "threat_state": event["state"],
            "state_reason": event.get("state_reason", ""),
            "top_evidence_score": event.get("top_evidence_score", 0.0),
            "top_uncertainty": event.get("top_uncertainty", 1.0),
            "plumes_count": event["tracked_plumes_count"],
            "persistent_count": event["persistent_plumes_count"],
            "plumes": event["plumes"],
            "annotated_image": data_url,
            "original_image": orig_url
        }


@router.get("/samples")
def get_sample_library():
    """
    Returns built-in sample images covering fire, early smoke, and non-fire challenge distractors.
    """
    samples = [
        {
            "id": "sample_fire_1",
            "name": "Active Wildfire Flame Front",
            "category": "FIRE",
            "description": "Visible forest flame front with high thermal signature.",
            "path": "D:/wildfire-detection/data/prepared/images/test/dfire_AoF00000.jpg"
        },
        {
            "id": "sample_smoke_1",
            "name": "Early Incipient Smoke Column",
            "category": "SMOKE",
            "description": "Faint vertical smoke column rising through dense tree canopy.",
            "path": "D:/wildfire-detection/data/prepared/images/test/dfire_AoF01469.jpg"
        },
        {
            "id": "sample_smoke_2",
            "name": "Low-Density White Smoke Wisp",
            "category": "SMOKE",
            "description": "Early stage smoldering ground fuel generating white plume.",
            "path": "D:/wildfire-detection/data/prepared/images/test/dfire_AoF00702.jpg"
        },
        {
            "id": "sample_distractor_clouds",
            "name": "Challenge Distractor: Dense Clouds",
            "category": "DISTRACTOR (NON-FIRE)",
            "description": "Cloud formation tested for false-positive rejection.",
            "path": "D:/wildfire-detection/data/distractors/clouds/clouds_001.jpg"
        },
        {
            "id": "sample_distractor_fog",
            "name": "Challenge Distractor: Mountain Fog",
            "category": "DISTRACTOR (NON-FIRE)",
            "description": "Atmospheric valley fog tested for false alarm rejection.",
            "path": "D:/wildfire-detection/data/distractors/fog/fog_001.jpg"
        }
    ]
    return samples


@router.post("/analyze-sample/{sample_id}")
def analyze_sample(
    sample_id: str,
    confidence_threshold: float = 0.35,
    uav_altitude: float = 100.0,
    gimbal_pitch: float = -45.0
):
    """Analyzes a selected sample from the library."""
    samples = {s["id"]: s["path"] for s in get_sample_library()}
    if sample_id not in samples:
        raise HTTPException(status_code=404, detail="Sample not found")

    path = samples[sample_id]
    image = cv2.imread(path)
    if image is None:
        raise HTTPException(status_code=500, detail="Sample image missing on disk")

    start_t = time.time()
    ai_engine.conf_threshold = confidence_threshold

    telemetry = UAVTelemetry(
        latitude=37.7749,
        longitude=-122.4194,
        altitude_agl=uav_altitude,
        heading_deg=45.0,
        gimbal_pitch_deg=gimbal_pitch,
        gimbal_yaw_rel_deg=0.0
    )

    annotated_frame, event = ai_engine.process_frame(
        image,
        timestamp=time.time(),
        telemetry=telemetry,
        is_single_image=True
    )
    latency_ms = (time.time() - start_t) * 1000.0

    _, buffer = cv2.imencode(".jpg", annotated_frame, [cv2.IMWRITE_JPEG_QUALITY, 88])
    b64_image = base64.b64encode(buffer).decode("utf-8")
    data_url = f"data:image/jpeg;base64,{b64_image}"

    _, orig_buf = cv2.imencode(".jpg", image, [cv2.IMWRITE_JPEG_QUALITY, 80])
    orig_b64 = base64.b64encode(orig_buf).decode("utf-8")
    orig_url = f"data:image/jpeg;base64,{orig_b64}"

    return {
        "sample_id": sample_id,
        "latency_ms": round(latency_ms, 2),
        "threat_state": event["state"],
        "plumes_count": event["tracked_plumes_count"],
        "persistent_count": event["persistent_plumes_count"],
        "plumes": event["plumes"],
        "annotated_image": data_url,
        "original_image": orig_url
    }
