"""
Temporal Persistence and Confidence Filter
Suppresses single-frame visual anomalies (glare, clouds, birds) by requiring multi-frame persistence.
"""

from typing import List, Dict
import numpy as np
from temporal.plume_tracker import TrackedPlume


class PersistenceFilter:
    """
    Evaluates temporal persistence, confidence momentum, and growth stability
    for tracked plumes across rolling frame windows.
    """

    def __init__(self, window_size: int = 10, alpha: float = 0.35, min_persistence_score: float = 0.5):
        """
        Args:
            window_size: Number of recent frames to evaluate.
            alpha: Exponential smoothing factor for EMA confidence (0 < alpha <= 1).
            min_persistence_score: Minimum ratio of hits in window to qualify as persistent.
        """
        self.window_size = window_size
        self.alpha = alpha
        self.min_persistence_score = min_persistence_score
        self.ema_confidences: Dict[int, float] = {}

    def process_tracks(self, tracks: List[TrackedPlume]) -> List[dict]:
        """
        Calculates persistence metrics for all active tracks.

        Returns:
            List of dicts containing track data enriched with temporal intelligence:
            - track_id
            - persistence_ratio (hits / age_in_window)
            - ema_confidence
            - is_persistent (bool)
            - growth_rate
            - state_candidate
        """
        results = []
        active_ids = set()

        for track in tracks:
            active_ids.add(track.track_id)
            
            # 1. Update Exponential Moving Average (EMA) Confidence
            if track.track_id not in self.ema_confidences:
                self.ema_confidences[track.track_id] = track.confidence
            else:
                prev_ema = self.ema_confidences[track.track_id]
                self.ema_confidences[track.track_id] = self.alpha * track.confidence + (1.0 - self.alpha) * prev_ema

            ema_conf = self.ema_confidences[track.track_id]

            # 2. Compute Persistence Ratio
            window_frames = min(track.age_frames, self.window_size)
            persistence_ratio = track.hits / max(1, window_frames)
            is_persistent = (track.hits >= 3) and (persistence_ratio >= self.min_persistence_score)

            # 3. Assess Growth Velocity
            growth = track.growth_rate

            results.append({
                "track_id": track.track_id,
                "class_id": track.class_id,
                "class_name": track.class_name,
                "bbox": track.bbox,
                "centroid": track.centroid,
                "current_confidence": track.confidence,
                "ema_confidence": round(float(ema_conf), 4),
                "hits": track.hits,
                "misses": track.misses,
                "age_frames": track.age_frames,
                "persistence_ratio": round(float(persistence_ratio), 4),
                "is_persistent": is_persistent,
                "growth_rate": round(float(growth), 4),
            })

        # Cleanup memory for inactive tracks
        stale_ids = [tid for tid in self.ema_confidences if tid not in active_ids]
        for tid in stale_ids:
            del self.ema_confidences[tid]

        return results