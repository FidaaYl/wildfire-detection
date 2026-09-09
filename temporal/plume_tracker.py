"""
Spatial-Temporal Multi-Object Plume Tracker
Associates raw frame detections across consecutive frames to track wildfire and smoke plumes.
"""

from dataclasses import dataclass, field
from typing import List, Dict, Optional, Tuple
import numpy as np


@dataclass
class TrackedPlume:
    """Represents a single persistent wildfire or smoke plume."""
    track_id: int
    class_id: int
    class_name: str
    bbox: List[float]                  # [x1, y1, x2, y2] normalized
    confidence: float
    history_bboxes: List[List[float]] = field(default_factory=list)
    history_confidences: List[float] = field(default_factory=list)
    history_timestamps: List[float] = field(default_factory=list)
    age_frames: int = 1
    hits: int = 1
    misses: int = 0
    confirmed: bool = False
    
    @property
    def centroid(self) -> Tuple[float, float]:
        """Returns (center_x, center_y) normalized."""
        return ((self.bbox[0] + self.bbox[2]) / 2.0, (self.bbox[1] + self.bbox[3]) / 2.0)
    
    @property
    def area(self) -> float:
        """Returns normalized bounding box area (w * h)."""
        w = max(0.0, self.bbox[2] - self.bbox[0])
        h = max(0.0, self.bbox[3] - self.bbox[1])
        return w * h
    
    @property
    def mean_confidence(self) -> float:
        """Average confidence across recent history."""
        if not self.history_confidences:
            return self.confidence
        return float(np.mean(self.history_confidences[-10:]))
    
    @property
    def growth_rate(self) -> float:
        """
        Calculates plume area expansion rate (% change per frame).
        Positive = expanding wildfire/smoke plume; near zero = static reflection.
        """
        if len(self.history_bboxes) < 3:
            return 0.0
        areas = []
        for b in self.history_bboxes[-5:]:
            w = max(0.0, b[2] - b[0])
            h = max(0.0, b[3] - b[1])
            areas.append(w * h)
        if areas[0] <= 1e-6:
            return 0.0
        return float((areas[-1] - areas[0]) / (areas[0] * len(areas)))


def calculate_iou(boxA: List[float], boxB: List[float]) -> float:
    """Computes Intersection over Union (IoU) between two bounding boxes."""
    xA = max(boxA[0], boxB[0])
    yA = max(boxA[1], boxB[1])
    xB = min(boxA[2], boxB[2])
    yB = min(boxA[3], boxB[3])

    inter_w = max(0.0, xB - xA)
    inter_h = max(0.0, yB - yA)
    inter_area = inter_w * inter_h

    areaA = (boxA[2] - boxA[0]) * (boxA[3] - boxA[1])
    areaB = (boxB[2] - boxB[0]) * (boxB[3] - boxB[1])

    union_area = areaA + areaB - inter_area
    if union_area <= 0:
        return 0.0
    return inter_area / union_area


class PlumeTracker:
    """
    Real-time spatial-temporal tracker for smoke and fire bounding boxes.
    Handles track creation, association, updates, and aging/deletion.
    """

    def __init__(self, iou_threshold: float = 0.25, max_misses: int = 4, min_hits_to_confirm: int = 3):
        self.iou_threshold = iou_threshold
        self.max_misses = max_misses
        self.min_hits_to_confirm = min_hits_to_confirm
        self.next_track_id = 1
        self.active_tracks: Dict[int, TrackedPlume] = {}

    def update(self, raw_detections: List[dict], timestamp: float) -> List[TrackedPlume]:
        """
        Updates active tracks with new frame detections.
        
        Args:
            raw_detections: List of dicts with keys:
                'bbox': [x1, y1, x2, y2]
                'confidence': float
                'class_id': int
                'class_name': str
            timestamp: Frame timestamp in seconds.
            
        Returns:
            List of currently active TrackedPlume instances.
        """
        # Increment age on existing tracks
        for t in self.active_tracks.values():
            t.age_frames += 1

        matched_tracks = set()
        matched_detections = set()

        # Step 1: Match detections to existing tracks via IoU matrix
        if self.active_tracks and raw_detections:
            track_ids = list(self.active_tracks.keys())
            iou_matrix = np.zeros((len(track_ids), len(raw_detections)), dtype=np.float32)

            for i, tid in enumerate(track_ids):
                track = self.active_tracks[tid]
                for j, det in enumerate(raw_detections):
                    # Prefer same class association, but allow fire/smoke transition
                    class_bonus = 0.1 if track.class_id == det['class_id'] else 0.0
                    iou = calculate_iou(track.bbox, det['bbox'])
                    iou_matrix[i, j] = iou + class_bonus

            # Greedy Hungarian-style matching
            while True:
                max_idx = np.unravel_index(np.argmax(iou_matrix), iou_matrix.shape)
                max_val = iou_matrix[max_idx]
                if max_val < self.iou_threshold:
                    break
                
                track_idx, det_idx = max_idx
                tid = track_ids[track_idx]
                
                if tid not in matched_tracks and det_idx not in matched_detections:
                    matched_tracks.add(tid)
                    matched_detections.add(det_idx)
                    
                    # Update matched track
                    det = raw_detections[det_idx]
                    track = self.active_tracks[tid]
                    track.bbox = det['bbox']
                    track.confidence = det['confidence']
                    track.class_id = det['class_id']
                    track.class_name = det['class_name']
                    track.history_bboxes.append(det['bbox'])
                    track.history_confidences.append(det['confidence'])
                    track.history_timestamps.append(timestamp)
                    track.hits += 1
                    track.misses = 0
                    if track.hits >= self.min_hits_to_confirm:
                        track.confirmed = True
                
                # Zero out row and col
                iou_matrix[track_idx, :] = -1.0
                iou_matrix[:, det_idx] = -1.0

        # Step 2: Handle unmatched tracks (missed in this frame)
        unmatched_track_ids = [tid for tid in self.active_tracks if tid not in matched_tracks]
        for tid in unmatched_track_ids:
            self.active_tracks[tid].misses += 1

        # Step 3: Create new tracks for unmatched detections
        for j, det in enumerate(raw_detections):
            if j not in matched_detections:
                new_track = TrackedPlume(
                    track_id=self.next_track_id,
                    class_id=det['class_id'],
                    class_name=det['class_name'],
                    bbox=det['bbox'],
                    confidence=det['confidence'],
                    history_bboxes=[det['bbox']],
                    history_confidences=[det['confidence']],
                    history_timestamps=[timestamp],
                    age_frames=1,
                    hits=1,
                    misses=0,
                    confirmed=False
                )
                self.active_tracks[self.next_track_id] = new_track
                self.next_track_id += 1

        # Step 4: Prune stale tracks that exceeded max_misses
        dead_ids = [tid for tid, t in self.active_tracks.items() if t.misses > self.max_misses]
        for tid in dead_ids:
            del self.active_tracks[tid]

        return list(self.active_tracks.values())