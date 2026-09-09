"""
Unified Temporal AI Wildfire Inference & Tracking Pipeline
Two-Stage Detection Architecture:
  Stage 1: Multi-scale neural candidate generation (YOLO11n + Adaptive SAHI Slicing)
  Stage 2: Spatial, temporal, optical chromaticity & environmental evidence verification
Produces 4-Tier Uncertainty-Calibrated States with Estimated Geolocation & CEP-95 Uncertainty.
"""

import time
import os
from typing import List, Dict, Any, Optional, Tuple
import cv2
import numpy as np
from ultralytics import YOLO

from .plume_tracker import PlumeTracker
from .persistence_filter import PersistenceFilter
from .state_machine import WildfireStateMachine, WildfireReliabilityState, WildfireState
from .geolocation import GeolocationEstimator, UAVTelemetry
from .sahi_engine import SahiInferenceEngine


class TemporalWildfireEngine:
    def __init__(
        self,
        weights_path: str = "D:/wildfire-detection/runs/detect/wildfire_yolo11n_master/weights/best.pt",
        conf_threshold: float = 0.35,
        iou_threshold: float = 0.40,
        device: Optional[str] = None
    ):
        self.conf_threshold = conf_threshold
        self.iou_threshold = iou_threshold
        
        # Load local YOLO11n weights
        if not os.path.exists(weights_path):
            raise FileNotFoundError(f"Model weights not found at: {weights_path}")
        
        self.model = YOLO(weights_path)
        self.device = device or ("cuda" if self.model.device.type == "cuda" else "cpu")
        
        # Initialize Sub-Engines
        self.tracker = PlumeTracker(iou_threshold=0.25, max_misses=8)
        self.filter = PersistenceFilter(window_size=10, alpha=0.35, min_persistence_score=0.5)
        self.state_machine = WildfireStateMachine(
            anomaly_evidence_threshold=0.22,
            suspicious_evidence_threshold=0.45,
            confirmed_evidence_threshold=0.70,
            persistence_hits_for_suspicious=3,
            persistence_hits_for_confirmed=6,
            deescalation_timeout_sec=3.5
        )
        self.geo_estimator = GeolocationEstimator()
        
        # Sliced Aided Hyper Inference (SAHI) for small and distant targets
        self.sahi_engine = SahiInferenceEngine(
            model=self.model,
            slice_height=640,
            slice_width=640,
            overlap_height_ratio=0.25,
            overlap_width_ratio=0.25,
            device=self.device
        )

    def process_frame(
        self,
        frame: np.ndarray,
        timestamp: Optional[float] = None,
        telemetry: Optional[UAVTelemetry] = None,
        is_single_image: bool = False,
        conf_threshold: Optional[float] = None
    ) -> Tuple[np.ndarray, Dict[str, Any]]:
        """
        Executes Two-Stage Spatial-Temporal Verification on incoming frame.
        Returns: (annotated_frame, canonical_event_dict)
        """
        if timestamp is None:
            timestamp = time.time()

        h, w = frame.shape[:2]
        active_thresh = conf_threshold if conf_threshold is not None else self.conf_threshold

        # Stage 1: Candidate Generation (SAHI for high-res / single image, YOLO for continuous stream)
        if is_single_image:
            raw_detections = self.sahi_engine.predict(
                image=frame,
                conf_threshold=active_thresh,
                half_precision=True
            )
        else:
            active_imgsz = 960 if (w >= 960 or h >= 540) else 640
            results = self.model.predict(
                source=frame,
                conf=active_thresh,
                iou=0.40,
                agnostic_nms=True,
                device=self.device,
                verbose=False,
                imgsz=active_imgsz
            )
            raw_detections = []
            if len(results) > 0 and results[0].boxes is not None:
                hsv = cv2.cvtColor(frame, cv2.COLOR_BGR2HSV)
                v_ch = hsv[:, :, 2]
                b_ch, g_ch, r_ch = cv2.split(frame)

                for box in results[0].boxes:
                    xyxyn = box.xyxyn[0].cpu().numpy().tolist()
                    conf = float(box.conf[0].cpu().item())
                    cls_id = int(box.cls[0].cpu().item())
                    cls_name = self.model.names.get(cls_id, f"class_{cls_id}").lower()

                    # Optical Spectral & Incandescence Crop Validation
                    bx1 = max(0, int(xyxyn[0] * w))
                    by1 = max(0, int(xyxyn[1] * h))
                    bx2 = min(w, int(xyxyn[2] * w))
                    by2 = min(h, int(xyxyn[3] * h))

                    flame_ratio = 0.0
                    if bx2 > bx1 and by2 > by1:
                        crop_w = bx2 - bx1
                        crop_h = by2 - by1
                        crop_total_px = crop_w * crop_h
                        crop_bgr = frame[by1:by2, bx1:bx2]
                        crop_hsv = hsv[by1:by2, bx1:bx2]
                        c_s = crop_hsv[:, :, 1] / 255.0
                        c_v = crop_hsv[:, :, 2]
                        c_b, c_g, c_r = cv2.split(crop_bgr)

                        # 1. Physical Incandescent Combustion Flame Core Check (R >= 220, R-B >= 60, V >= 200, S >= 0.35)
                        flame_pixels = int(np.sum((c_r >= 220) & ((c_r.astype(int) - c_b.astype(int)) >= 60) & (c_v >= 200) & (c_s >= 0.35)))
                        flame_ratio = float(flame_pixels / float(max(1, crop_total_px)))

                        # 2. Cold Water Vapor Moisture (Fog/Clouds) vs Aerosol Smoke
                        bright_mask = (c_v >= 135)
                        avg_sat = float(np.mean(c_s[bright_mask])) if np.sum(bright_mask) > 0 else 0.0
                        
                        # 2. Aerosol Soot / Dark Ground Attenuation vs White Water Vapor Moisture
                        soot_mask = (c_v < 140) & (c_v > 40)
                        soot_ratio = float(np.sum(soot_mask) / float(max(1, crop_total_px)))

                        # Passing mountain fog has low saturation (S < 0.18), no flame, and minimal dark soot attenuation (soot_ratio < 0.10)
                        is_fog = (avg_sat < 0.18) and (flame_ratio < 0.008) and (soot_ratio < 0.10)
                        if is_fog:
                            continue  # Cleanly suppress passing mountain fog / canopy mist

                        # 3. Daylight Blue Sky & Atmospheric Cloud Rejection (Cumulus / Cirrus)
                        blue_sky_mask = (crop_hsv[:, :, 0] >= 85) & (crop_hsv[:, :, 0] <= 140) & (c_s >= 0.10)
                        blue_ratio = float(np.sum(blue_sky_mask) / float(max(1, crop_total_px)))
                        white_cloud_mask = (c_v >= 150) & (c_s < 0.22)
                        white_cloud_ratio = float(np.sum(white_cloud_mask) / float(max(1, crop_total_px)))

                        is_cloud = (blue_ratio >= 0.12 or (blue_ratio + white_cloud_ratio >= 0.30)) and (flame_ratio < 0.005)
                        if is_cloud:
                            continue  # Cleanly suppress daytime cumulus/cirrus clouds against blue sky

                        # Real fire strictly requires an active, dense incandescent combustion core
                        has_flame_core = (flame_ratio >= 0.02 and flame_pixels >= 80)
                        if has_flame_core:
                            cls_name = "fire"
                            cls_id = 0
                        else:
                            cls_name = "smoke"
                            cls_id = 1

                    raw_detections.append({
                        "bbox": xyxyn,
                        "confidence": conf,
                        "class_id": cls_id,
                        "class_name": cls_name,
                        "flame_ratio": flame_ratio
                    })

        # Filter out invalid full-frame artifacts while preserving panoramic wildfires up to 99%
        filtered_raw = []
        for det in raw_detections:
            b = det["bbox"]
            area = (b[2] - b[0]) * (b[3] - b[1])
            if area < 0.99:
                filtered_raw.append(det)
        raw_detections = filtered_raw

        # Stage 2: Spatial-Temporal Multi-Object Tracking & Evidence Corroboration
        if is_single_image:
            enriched_tracks = []
            for i, det in enumerate(raw_detections):
                bbox = det["bbox"]
                centroid = [(bbox[0] + bbox[2]) / 2.0, (bbox[1] + bbox[3]) / 2.0]
                conf = det["confidence"]
                enriched_tracks.append({
                    "track_id": i + 1,
                    "bbox": bbox,
                    "centroid": centroid,
                    "confidence": conf,
                    "ema_confidence": conf,
                    "class_name": det["class_name"],
                    "flame_ratio": det.get("flame_ratio", 0.05 if det["class_name"] == "fire" else 0.0),
                    "persistence_ratio": 1.0,
                    "is_persistent": True,
                    "growth_rate": 0.0,
                    "upward_velocity": 0.0,
                    "first_seen": timestamp,
                    "last_seen": timestamp,
                    "hit_streak": 8,
                    "hits": 8,
                    "total_hits": 8,
                    "misses": 0
                })
        else:
            active_tracks = self.tracker.update(raw_detections, timestamp)
            enriched_tracks = self.filter.process_tracks(active_tracks)

        # Stage 3: Geolocation & Positional Uncertainty Estimation
        for track in enriched_tracks:
            if telemetry:
                geo_res = self.geo_estimator.estimate_target_coordinates(telemetry, track["centroid"])
                if geo_res:
                    t_lat, t_lon, g_dist, unc_m, g_meta = geo_res
                    track["target_lat"] = t_lat
                    track["target_lon"] = t_lon
                    track["ground_distance_m"] = g_dist
                    track["uncertainty_radius_m"] = unc_m
                    track["geo_meta"] = g_meta
                else:
                    track["target_lat"] = None
                    track["target_lon"] = None
                    track["ground_distance_m"] = None
                    track["uncertainty_radius_m"] = 50.0
            else:
                track["target_lat"] = None
                track["target_lon"] = None
                track["ground_distance_m"] = None
                track["uncertainty_radius_m"] = 50.0

        # Stage 4: 4-Tier Bayesian State Machine Update
        current_state, transition_reason, top_evidence, top_uncertainty = self.state_machine.update(enriched_tracks, timestamp)

        if is_single_image and enriched_tracks:
            has_fire = any(t["class_name"] == "fire" and t.get("flame_ratio", 0) >= 0.02 for t in enriched_tracks)
            current_state = WildfireReliabilityState.CONFIRMED_WILDFIRE if has_fire else WildfireReliabilityState.SUSPICIOUS_SMOKE

        # Stage 5: Tactical Heads-Up Display (HUD)
        annotated_frame = self._render_hud(
            frame.copy(),
            enriched_tracks,
            current_state,
            transition_reason,
            top_evidence,
            top_uncertainty,
            timestamp,
            telemetry
        )

        # Stage 6: Canonical Event Package
        event = {
            "timestamp": timestamp,
            "state": current_state.value,
            "state_reason": transition_reason,
            "top_evidence_score": round(top_evidence, 3),
            "top_uncertainty": round(top_uncertainty, 3),
            "raw_detection_count": len(raw_detections),
            "tracked_plumes_count": len(enriched_tracks),
            "persistent_plumes_count": len([t for t in enriched_tracks if t.get("is_persistent", False)]),
            "plumes": enriched_tracks
        }

        return annotated_frame, event

    def _render_hud(
        self,
        frame: np.ndarray,
        tracks: List[Dict[str, Any]],
        state: WildfireReliabilityState,
        reason: str,
        evidence: float,
        uncertainty: float,
        timestamp: float,
        telemetry: Optional[UAVTelemetry]
    ) -> np.ndarray:
        h, w = frame.shape[:2]
        
        # Color Palette for 4-Tier States
        state_colors = {
            WildfireReliabilityState.NORMAL: (34, 197, 94),          # Emerald Green
            WildfireReliabilityState.POSSIBLE_ANOMALY: (234, 179, 8),# Amber Yellow
            WildfireReliabilityState.SUSPICIOUS_SMOKE: (249, 115, 22),# Orange
            WildfireReliabilityState.CONFIRMED_WILDFIRE: (239, 68, 68)# Bright Red
        }
        badge_color = state_colors.get(state, (34, 197, 94))

        # Top Tactical Status Banner
        cv2.rectangle(frame, (0, 0), (w, 42), (15, 23, 42), -1)
        cv2.rectangle(frame, (0, 40), (w, 42), badge_color, -1)

        status_text = f"STATE: {state.value} | EVIDENCE: {evidence:.1%} | UNCERTAINTY: {uncertainty:.1%}"
        cv2.putText(frame, status_text, (16, 26), cv2.FONT_HERSHEY_SIMPLEX, 0.65, (255, 255, 255), 2, cv2.LINE_AA)

        # Draw Target Bounding Boxes
        for track in tracks:
            b = track["bbox"]
            x1, y1 = int(b[0] * w), int(b[1] * h)
            x2, y2 = int(b[2] * w), int(b[3] * h)

            is_fire = (track["class_name"] == "fire")
            box_color = (0, 0, 245) if is_fire else (0, 165, 255)
            
            # Corner Bracket Accents
            cv2.rectangle(frame, (x1, y1), (x2, y2), box_color, 2)
            corner_len = min(20, (x2 - x1) // 4, (y2 - y1) // 4)
            cv2.line(frame, (x1, y1), (x1 + corner_len, y1), box_color, 4)
            cv2.line(frame, (x1, y1), (x1, y1 + corner_len), box_color, 4)
            cv2.line(frame, (x2, y1), (x2 - corner_len, y1), box_color, 4)
            cv2.line(frame, (x2, y1), (x2, y1 + corner_len), box_color, 4)
            cv2.line(frame, (x1, y2), (x1 + corner_len, y2), box_color, 4)
            cv2.line(frame, (x1, y2), (x1, y2 - corner_len), box_color, 4)
            cv2.line(frame, (x2, y2), (x2 - corner_len, y2), box_color, 4)
            cv2.line(frame, (x2, y2), (x2, y2 - corner_len), box_color, 4)

            # Label Badge
            ev_score = track.get("evidence_score", track["confidence"])
            unc_r = track.get("uncertainty_radius_m", 15.0)
            label = f"#{track['track_id']} {track['class_name'].upper()} {ev_score:.1%} (r~{unc_r:.0f}m)"
            (lw, lh), _ = cv2.getTextSize(label, cv2.FONT_HERSHEY_SIMPLEX, 0.50, 1)
            cv2.rectangle(frame, (x1, max(0, y1 - lh - 8)), (x1 + lw + 8, max(lh + 8, y1)), (15, 23, 42), -1)
            cv2.putText(frame, label, (x1 + 4, max(lh + 4, y1 - 4)), cv2.FONT_HERSHEY_SIMPLEX, 0.50, (255, 255, 255), 1, cv2.LINE_AA)

        return frame