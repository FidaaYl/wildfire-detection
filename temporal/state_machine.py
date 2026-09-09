"""
Wildfire Multi-Tier Reliability & Bayesian State Machine
Implements a 4-tier incident escalation hierarchy:
  - NORMAL (0.0): Clear forest canopy, sunlit terrain, benign cool fog/clouds.
  - POSSIBLE_ANOMALY (1.0): Initial weak/isolated candidate detection undergoing multi-frame investigation.
  - SUSPICIOUS_SMOKE (2.0): Spatially consistent plume exhibiting persistent growth and optical aerosol properties.
  - CONFIRMED_WILDFIRE (3.0): Multi-frame corroborated, high-evidence plume or verified incandescent combustion flame front.

Computes a continuous Bayesian Multi-Evidence Score E in [0.0, 1.0] integrating:
  1. Neural Base Confidence (YOLO11n + SAHI)
  2. Spatial Track & Centroid Stability
  3. Temporal Persistence & Hit Streak
  4. Optical Chromaticity & Incandescent Flame Ratio
  5. Atmospheric Transmission Context
"""

from enum import Enum
from typing import List, Dict, Any, Tuple
import numpy as np
import time


class WildfireReliabilityState(Enum):
    NORMAL = "NORMAL"
    POSSIBLE_ANOMALY = "POSSIBLE_ANOMALY"
    SUSPICIOUS_SMOKE = "SUSPICIOUS_SMOKE"
    CONFIRMED_WILDFIRE = "CONFIRMED_WILDFIRE"


# Backwards-compatibility alias
WildfireState = WildfireReliabilityState


class WildfireStateMachine:
    def __init__(
        self,
        anomaly_evidence_threshold: float = 0.22,
        suspicious_evidence_threshold: float = 0.45,
        confirmed_evidence_threshold: float = 0.70,
        persistence_hits_for_suspicious: int = 3,
        persistence_hits_for_confirmed: int = 6,
        deescalation_timeout_sec: float = 3.5
    ):
        self.anomaly_thresh = anomaly_evidence_threshold
        self.suspicious_thresh = suspicious_evidence_threshold
        self.confirmed_thresh = confirmed_evidence_threshold
        
        self.hits_suspicious = persistence_hits_for_suspicious
        self.hits_confirmed = persistence_hits_for_confirmed
        self.deescalation_timeout = deescalation_timeout_sec

        self.current_state = WildfireReliabilityState.NORMAL
        self.last_threat_timestamp = 0.0
        self.state_history = []
        self.active_evidence_score = 0.0
        self.active_uncertainty = 1.0

    def compute_evidence_score(self, track: Dict[str, Any]) -> Tuple[float, float, Dict[str, float]]:
        """
        Computes a calibrated Bayesian multi-evidence score E in [0.0, 1.0]
        and estimated uncertainty U in [0.0, 1.0].
        """
        # 1. Base Neural Confidence (0.0 to 1.0)
        raw_conf = float(track.get("confidence", 0.0))
        ema_conf = float(track.get("ema_confidence", raw_conf))
        neural_weight = 0.35
        neural_score = (0.6 * raw_conf + 0.4 * ema_conf)

        # 2. Temporal Persistence & Hit Streak
        hits = int(track.get("hits", track.get("hit_streak", 1)))
        persistence_ratio = float(track.get("persistence_ratio", min(1.0, hits / 5.0)))
        streak_score = min(1.0, hits / float(self.hits_confirmed))
        temporal_weight = 0.30
        temporal_score = 0.5 * persistence_ratio + 0.5 * streak_score

        # 3. Optical Physics & Incandescence Signature
        is_fire = (track.get("class_name", "").lower() == "fire")
        flame_ratio = float(track.get("flame_ratio", 0.05 if is_fire else 0.0))
        optical_weight = 0.25
        if is_fire or flame_ratio >= 0.02:
            optical_score = min(1.0, 0.70 + flame_ratio * 5.0)
        else:
            optical_score = 0.55  # Neutral aerosol smoke baseline

        # 4. Spatial Track Stability (Centroid consistency)
        misses = int(track.get("misses", 0))
        spatial_weight = 0.10
        spatial_score = max(0.0, 1.0 - (misses * 0.25))

        # Composite Evidence Calculation
        evidence = (
            neural_weight * neural_score +
            temporal_weight * temporal_score +
            optical_weight * optical_score +
            spatial_weight * spatial_score
        )
        evidence = float(np.clip(evidence, 0.0, 1.0))

        # Positional & Classification Uncertainty
        uncertainty = float(np.clip(1.0 - (0.5 * evidence + 0.5 * streak_score), 0.05, 0.95))

        breakdown = {
            "neural_evidence": round(neural_score, 3),
            "temporal_evidence": round(temporal_score, 3),
            "optical_evidence": round(optical_score, 3),
            "spatial_evidence": round(spatial_score, 3),
            "composite_evidence": round(evidence, 3),
            "uncertainty": round(uncertainty, 3)
        }

        return evidence, uncertainty, breakdown

    def update(
        self,
        tracks: List[Dict[str, Any]],
        timestamp: float
    ) -> Tuple[WildfireReliabilityState, str, float, float]:
        """
        Evaluates active tracks and transitions the 4-tier reliability state.
        Returns: (state, transition_reason, top_evidence_score, top_uncertainty)
        """
        if not tracks:
            time_since_threat = timestamp - self.last_threat_timestamp
            if self.current_state != WildfireReliabilityState.NORMAL and time_since_threat < self.deescalation_timeout:
                reason = f"HOLDING_VERIFICATION (Grace period: {time_since_threat:.1f}s / {self.deescalation_timeout:.1f}s)"
                return self.current_state, reason, self.active_evidence_score * 0.9, self.active_uncertainty
            else:
                self.current_state = WildfireReliabilityState.NORMAL
                self.active_evidence_score = 0.0
                self.active_uncertainty = 1.0
                return WildfireReliabilityState.NORMAL, "NO_ANOMALY_DETECTED", 0.0, 1.0

        # Evaluate highest evidence track
        best_evidence = 0.0
        best_uncertainty = 1.0
        best_track = None
        best_breakdown = {}

        for track in tracks:
            ev, unc, bd = self.compute_evidence_score(track)
            track["evidence_score"] = ev
            track["uncertainty"] = unc
            track["evidence_breakdown"] = bd
            if ev > best_evidence:
                best_evidence = ev
                best_uncertainty = unc
                best_track = track
                best_breakdown = bd

        self.last_threat_timestamp = timestamp
        self.active_evidence_score = best_evidence
        self.active_uncertainty = best_uncertainty

        hits = int(best_track.get("hits", best_track.get("hit_streak", 1)))
        is_flame = (best_track.get("class_name", "").lower() == "fire" and best_track.get("flame_ratio", 0) >= 0.02)
        raw_conf = float(best_track.get("confidence", 0.0))

        # Escalation Logic:
        if is_flame and (best_evidence >= self.confirmed_thresh or raw_conf >= 0.35):
            new_state = WildfireReliabilityState.CONFIRMED_WILDFIRE
            reason = f"Active combustion flame front confirmed (Evidence: {best_evidence:.1%}, Hits: {hits})"
        elif best_evidence >= self.confirmed_thresh and hits >= self.hits_confirmed:
            new_state = WildfireReliabilityState.CONFIRMED_WILDFIRE
            reason = f"Persistent multi-frame corroborated wildfire plume (Evidence: {best_evidence:.1%}, Hits: {hits})"
        elif best_evidence >= self.suspicious_thresh or hits >= self.hits_suspicious:
            new_state = WildfireReliabilityState.SUSPICIOUS_SMOKE
            reason = f"Suspicious smoke plume tracked across frames (Evidence: {best_evidence:.1%}, Hits: {hits})"
        elif best_evidence >= self.anomaly_thresh or raw_conf >= 0.15:
            new_state = WildfireReliabilityState.POSSIBLE_ANOMALY
            reason = f"Incipient thermal/smoke anomaly detected, undergoing verification (Evidence: {best_evidence:.1%})"
        else:
            new_state = WildfireReliabilityState.NORMAL
            reason = f"Low-evidence optical anomaly below operational threshold ({best_evidence:.1%})"

        if new_state != self.current_state:
            self.state_history.append({
                "timestamp": timestamp,
                "from_state": self.current_state.value,
                "to_state": new_state.value,
                "reason": reason,
                "evidence": round(best_evidence, 3)
            })
            if len(self.state_history) > 100:
                self.state_history.pop(0)

        self.current_state = new_state
        return self.current_state, reason, best_evidence, best_uncertainty