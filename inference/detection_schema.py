"""
detection_schema.py - Structured Detection Event Schema
========================================================
Defines the canonical data model for wildfire and smoke detection events.
Designed for direct integration with:
- Phase 2 Temporal Decision Engine
- Phase 3/5 UAV Telemetry Association
- Phase 6 FastAPI Backend & Database
- Phase 7 Real-time GIS Dashboard
"""

import json
from datetime import datetime, timezone
from typing import List, Dict, Any, Optional
from dataclasses import dataclass, asdict, field


@dataclass
class BoundingBox:
    # Pixel coordinates [x1, y1, x2, y2]
    x1: float
    y1: float
    x2: float
    y2: float
    # Normalized coordinates [0.0 - 1.0]
    x_center_norm: float
    y_center_norm: float
    width_norm: float
    height_norm: float


@dataclass
class SingleDetection:
    class_id: int               # 0: fire, 1: smoke
    class_name: str             # "fire" or "smoke"
    confidence: float           # 0.0 - 1.0
    bbox: BoundingBox
    area_pixels: float
    aspect_ratio: float


@dataclass
class FrameDetectionEvent:
    event_id: str
    source_type: str            # "image", "video_stream", "uav_camera"
    source_name: str            # filename or stream URI
    frame_index: int
    timestamp_utc: str
    image_width: int
    image_height: int
    inference_time_ms: float
    detections: List[SingleDetection] = field(default_factory=list)
    # Metadata fields for UAV integration in later phases
    uav_telemetry: Optional[Dict[str, Any]] = None

    @property
    def has_fire(self) -> bool:
        return any(d.class_name == "fire" for d in self.detections)

    @property
    def has_smoke(self) -> bool:
        return any(d.class_name == "smoke" for d in self.detections)

    @property
    def max_confidence(self) -> float:
        if not self.detections:
            return 0.0
        return max(d.confidence for d in self.detections)

    def to_dict(self) -> Dict[str, Any]:
        return asdict(self)

    def to_json(self, indent=2) -> str:
        return json.dumps(self.to_dict(), indent=indent)


def create_detection_event(
    source_name: str,
    frame_index: int,
    image_width: int,
    image_height: int,
    inference_time_ms: float,
    raw_boxes: list,
    source_type: str = "image",
    uav_telemetry: Optional[dict] = None
) -> FrameDetectionEvent:
    """Helper to convert raw YOLO prediction outputs into standard FrameDetectionEvent."""
    detections = []
    
    for box in raw_boxes:
        # Box coordinates
        xyxy = box.xyxy[0].cpu().numpy()
        x1, y1, x2, y2 = float(xyxy[0]), float(xyxy[1]), float(xyxy[2]), float(xyxy[3])
        
        # Normalized
        bw = (x2 - x1)
        bh = (y2 - y1)
        xc = x1 + bw / 2.0
        yc = y1 + bh / 2.0

        bbox_obj = BoundingBox(
            x1=round(x1, 1),
            y1=round(y1, 1),
            x2=round(x2, 1),
            y2=round(y2, 1),
            x_center_norm=round(xc / image_width, 4),
            y_center_norm=round(yc / image_height, 4),
            width_norm=round(bw / image_width, 4),
            height_norm=round(bh / image_height, 4)
        )

        cls_id = int(box.cls[0])
        cls_name = "fire" if cls_id == 0 else "smoke"
        conf = float(box.conf[0])

        detections.append(SingleDetection(
            class_id=cls_id,
            class_name=cls_name,
            confidence=round(conf, 4),
            bbox=bbox_obj,
            area_pixels=round(bw * bh, 1),
            aspect_ratio=round(bw / max(1.0, bh), 3)
        ))

    event_id = f"EVT_{datetime.now(timezone.utc).strftime('%Y%m%d_%H%M%S')}_{frame_index:06d}"
    
    return FrameDetectionEvent(
        event_id=event_id,
        source_type=source_type,
        source_name=source_name,
        frame_index=frame_index,
        timestamp_utc=datetime.now(timezone.utc).isoformat(),
        image_width=image_width,
        image_height=image_height,
        inference_time_ms=round(inference_time_ms, 2),
        detections=detections,
        uav_telemetry=uav_telemetry
    )