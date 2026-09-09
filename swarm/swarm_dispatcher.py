"""
Autonomous Swarm Dispatcher and Task Allocation Engine
Coordinates secondary drone dispatches, optimizes task reallocation, and maintains forest coverage.
"""

from typing import Dict, List, Optional, Set
import math
import json
import time

from net.mqtt_client import MQTTBrokerRouter, MQTTMessage
from swarm.target_correlator import MultiUAVTargetCorrelator, WildfireIncident


class SwarmDispatcher:
    """
    Central autonomous coordinator managing dynamic drone task allocation and emergency response.
    """

    METERS_PER_DEG_LAT = 111320.0

    def __init__(self, broker: MQTTBrokerRouter, correlator: Optional[MultiUAVTargetCorrelator] = None):
        self.broker = broker
        self.correlator = correlator or MultiUAVTargetCorrelator(cluster_radius_m=60.0)
        self.fleet_telemetry: Dict[str, dict] = {}
        self.incident_assignments: Dict[str, str] = {}  # incident_id -> assigned_uav_id
        self.dispatched_uavs: Set[str] = set()

        # Subscribe to all telemetry and detections
        self.broker.subscribe("uav/+/telemetry", self._on_telemetry)
        self.broker.subscribe("uav/+/detections", self._on_detection)

    def _on_telemetry(self, msg: MQTTMessage):
        data = json.loads(msg.payload) if isinstance(msg.payload, str) else msg.payload
        uav_id = data.get("uav_id")
        if uav_id:
            self.fleet_telemetry[uav_id] = data

    def _on_detection(self, msg: MQTTMessage):
        data = json.loads(msg.payload) if isinstance(msg.payload, str) else msg.payload
        uav_id = data.get("uav_id", "UNKNOWN")
        state = data.get("state", "NORMAL")
        timestamp = data.get("timestamp", time.time())

        # Ingest plumes with estimated GPS
        for plume in data.get("plumes", []):
            target_lat = plume.get("target_lat")
            target_lon = plume.get("target_lon")
            conf = plume.get("ema_confidence", 0.5)

            if target_lat and target_lon:
                incident, is_new = self.correlator.ingest_detection(
                    uav_id=uav_id,
                    target_lat=target_lat,
                    target_lon=target_lon,
                    confidence=conf,
                    state=state,
                    timestamp=timestamp
                )

                # Evaluate autonomous secondary dispatch
                self._evaluate_dispatch_decision(incident, detecting_uav=uav_id)

    def _evaluate_dispatch_decision(self, incident: WildfireIncident, detecting_uav: str):
        """
        Determines if a secondary standby or neighboring drone should be dispatched to inspect the fire.
        """
        # If incident already assigned an inspector, skip
        if incident.incident_id in self.incident_assignments:
            return

        # Find best available drone (not currently inspecting, preferably Standby QRF like UAV-03)
        best_uav: Optional[str] = None
        min_dist = float("inf")

        for uav_id, telem in self.fleet_telemetry.items():
            if uav_id == detecting_uav or uav_id in self.dispatched_uavs:
                continue

            # Compute distance to incident
            d_lat = (telem["lat"] - incident.latitude) * self.METERS_PER_DEG_LAT
            d_lon = (telem["lon"] - incident.longitude) * (self.METERS_PER_DEG_LAT * math.cos(math.radians(incident.latitude)))
            dist = math.hypot(d_lat, d_lon)

            # Prioritize dedicated standby drone UAV-03 if available
            if "UAV-03" in uav_id:
                dist *= 0.5  # Heavy priority bonus for QRF

            if dist < min_dist:
                min_dist = dist
                best_uav = uav_id

        if best_uav:
            self.incident_assignments[incident.incident_id] = best_uav
            self.dispatched_uavs.add(best_uav)
            print(f"\n[SWARM DISPATCH] Incident {incident.incident_id} ({incident.state}) -> Autonomously Dispatching {best_uav} to Ground GPS ({incident.latitude:.5f}, {incident.longitude:.5f})")

            # Dispatch GCS command to assigned drone via MQTT
            dispatch_cmd = {
                "action": "DISPATCH_INSPECT",
                "incident_id": incident.incident_id,
                "target_lat": incident.latitude,
                "target_lon": incident.longitude
            }
            self.broker.publish(MQTTMessage(f"uav/{best_uav}/command", dispatch_cmd))

            # Command the detecting UAV to resume its primary patrol sector
            resume_cmd = {
                "action": "RESUME_PATROL",
                "reason": f"Secondary drone {best_uav} deployed to incident {incident.incident_id}"
            }
            self.broker.publish(MQTTMessage(f"uav/{detecting_uav}/command", resume_cmd))