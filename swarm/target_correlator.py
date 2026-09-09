"""
Spatial-Temporal Multi-UAV Target Correlator
Fuses wildfire detections across multiple UAVs observing from different viewing angles,
eliminating duplicate alarms and computing multi-view spatial confidence ratings.
"""

from dataclasses import dataclass, field
from typing import Dict, List, Set, Tuple, Optional
import math
import time


@dataclass
class WildfireIncident:
    """Represents a unified, multi-view verified wildfire incident on the ground."""
    incident_id: str
    latitude: float
    longitude: float
    reporting_uavs: Set[str] = field(default_factory=set)
    confidence_history: List[float] = field(default_factory=list)
    state: str = "SUSPECTED_FIRE"
    first_detected_time: float = 0.0
    last_updated_time: float = 0.0
    total_observation_count: int = 0
    multi_view_verified: bool = False

    @property
    def fused_confidence(self) -> float:
        """Weighted multi-view confidence score."""
        if not self.confidence_history:
            return 0.5
        base_conf = float(sum(self.confidence_history[-10:]) / len(self.confidence_history[-10:]))
        # Multi-UAV verification boost (+15% confidence when confirmed by >=2 independent drones)
        if len(self.reporting_uavs) >= 2:
            base_conf = min(0.99, base_conf * 1.15)
        return round(base_conf, 4)


class MultiUAVTargetCorrelator:
    """
    Spatial-temporal clustering engine for multi-agent sensor fusion.
    """

    METERS_PER_DEG_LAT = 111320.0

    def __init__(self, cluster_radius_m: float = 60.0):
        """
        Args:
            cluster_radius_m: Maximum distance (meters) to consider detections as the same wildfire incident.
        """
        self.cluster_radius_m = cluster_radius_m
        self.incidents: Dict[str, WildfireIncident] = {}
        self.next_incident_id = 1

    def calculate_ground_distance(self, lat1: float, lon1: float, lat2: float, lon2: float) -> float:
        """Computes Euclidean ground distance in meters between two GPS coordinates."""
        d_lat = (lat2 - lat1) * self.METERS_PER_DEG_LAT
        mean_lat = math.radians((lat1 + lat2) / 2.0)
        d_lon = (lon2 - lon1) * (self.METERS_PER_DEG_LAT * math.cos(mean_lat))
        return math.hypot(d_lat, d_lon)

    def ingest_detection(
        self,
        uav_id: str,
        target_lat: float,
        target_lon: float,
        confidence: float,
        state: str,
        timestamp: float
    ) -> Tuple[WildfireIncident, bool]:
        """
        Ingests a detection from any UAV and correlates with active incidents.

        Returns:
            Tuple of (WildfireIncident, is_new_incident: bool)
        """
        matched_incident: Optional[WildfireIncident] = None
        min_dist = float("inf")

        # 1. Search for existing spatial cluster
        for inc in self.incidents.values():
            dist = self.calculate_ground_distance(inc.latitude, inc.longitude, target_lat, target_lon)
            if dist <= self.cluster_radius_m and dist < min_dist:
                min_dist = dist
                matched_incident = inc

        # 2. Update Existing Incident (Multi-view fusion)
        if matched_incident:
            matched_incident.reporting_uavs.add(uav_id)
            matched_incident.confidence_history.append(confidence)
            matched_incident.last_updated_time = timestamp
            matched_incident.total_observation_count += 1
            
            # Running average coordinate refinement
            n = matched_incident.total_observation_count
            matched_incident.latitude = matched_incident.latitude + (target_lat - matched_incident.latitude) / min(n, 20)
            matched_incident.longitude = matched_incident.longitude + (target_lon - matched_incident.longitude) / min(n, 20)

            # Elevate state if multi-view confirmed
            if len(matched_incident.reporting_uavs) >= 2:
                matched_incident.multi_view_verified = True
                if matched_incident.state in ["POSSIBLE_SMOKE", "SUSPECTED_FIRE"]:
                    matched_incident.state = "CONFIRMED_FIRE"

            return matched_incident, False

        # 3. Create New Unified Incident
        inc_id = f"INC-{self.next_incident_id:03d}"
        self.next_incident_id += 1

        new_incident = WildfireIncident(
            incident_id=inc_id,
            latitude=target_lat,
            longitude=target_lon,
            reporting_uavs={uav_id},
            confidence_history=[confidence],
            state=state,
            first_detected_time=timestamp,
            last_updated_time=timestamp,
            total_observation_count=1,
            multi_view_verified=False
        )
        self.incidents[inc_id] = new_incident
        return new_incident, True

    def get_all_incidents(self) -> List[dict]:
        """Returns JSON-serializable list of all tracked wildfire incidents."""
        return [
            {
                "incident_id": inc.incident_id,
                "latitude": round(inc.latitude, 6),
                "longitude": round(inc.longitude, 6),
                "state": inc.state,
                "reporting_uavs": list(inc.reporting_uavs),
                "multi_view_verified": inc.multi_view_verified,
                "fused_confidence": inc.fused_confidence,
                "total_observations": inc.total_observation_count,
                "first_detected": round(inc.first_detected_time, 2),
                "last_updated": round(inc.last_updated_time, 2)
            }
            for inc in self.incidents.values()
        ]