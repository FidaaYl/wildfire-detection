"""
Multi-UAV Fleet Orchestrator
Manages concurrent simulation, kinematics, perception pipelines, and telemetry for multiple UAV agents.
"""

from typing import List, Dict, Tuple, Optional, Any
import math
import numpy as np

from sim.uav_dynamics import UAVDynamics, UAVState
from sim.mission_controller import MissionController, MissionMode
from sim.camera_simulator import CameraSimulator
from sim.mavlink_bridge import MAVLinkBridge
from net.mqtt_client import MQTTBrokerRouter, UAVMQTTClient
from temporal.temporal_pipeline import TemporalWildfireEngine
from temporal.geolocation import UAVTelemetry


class UAVAgent:
    """Represents an individual autonomous drone in the multi-UAV fleet."""
    def __init__(
        self,
        uav_id: str,
        base_lat: float,
        base_lon: float,
        initial_x: float = 0.0,
        initial_y: float = 0.0,
        initial_alt: float = 100.0,
        broker: Optional[MQTTBrokerRouter] = None,
        ai_engine: Optional[TemporalWildfireEngine] = None,
        weights_path: str = "D:/wildfire-detection/runs/detect/wildfire_yolo11n/weights/best.pt"
    ):
        self.uav_id = uav_id
        self.dynamics = UAVDynamics(base_latitude=base_lat, base_longitude=base_lon, initial_altitude=initial_alt)
        self.dynamics.state.x = initial_x
        self.dynamics.state.y = initial_y

        self.controller = MissionController(home_lat=base_lat, home_lon=base_lon, patrol_altitude=initial_alt)
        self.camera = CameraSimulator()
        self.ai_engine = ai_engine or TemporalWildfireEngine(weights_path=weights_path, conf_threshold=0.25)
        self.mavlink = MAVLinkBridge(system_id=int(uav_id.split("-")[-1]))
        self.mqtt_client = UAVMQTTClient(uav_id=uav_id, broker=broker)

        # Wire command callback
        self.mqtt_client.command_callback = self._handle_gcs_command
        self.last_detection_event: Optional[dict] = None

    def _handle_gcs_command(self, cmd: dict):
        """Processes dispatched GCS commands."""
        action = cmd.get("action")
        if action == "DISPATCH_INSPECT":
            target_lat = cmd.get("target_lat")
            target_lon = cmd.get("target_lon")
            if target_lat and target_lon:
                print(f"[{self.uav_id}] Received DISPATCH_INSPECT -> Rerouting to ({target_lat:.5f}, {target_lon:.5f})")
                self.controller.trigger_threat_inspection(target_lat, target_lon)
        elif action == "RESUME_PATROL":
            print(f"[{self.uav_id}] Received RESUME_PATROL -> Resuming sector search grid")
            self.controller.resume_patrol_grid()
        elif action == "RTL":
            print(f"[{self.uav_id}] Received RTL -> Returning to Home Base")
            self.controller.mode = MissionMode.RETURN_TO_LAUNCH

    def step(self, wildfire_targets: List[Dict[str, float]], sim_time: float, dt: float = 0.2) -> Tuple[UAVState, dict]:
        """
        Executes one synchronized simulation step for this UAV agent.
        """
        # 1. Guidance & Physics update
        vx_cmd, vy_cmd, z_cmd, yaw_cmd, pitch_cmd = self.controller.update(self.dynamics.state, dt=dt)
        self.dynamics.state.gimbal_pitch_deg = pitch_cmd
        state = self.dynamics.step(target_vx=vx_cmd, target_vy=vy_cmd, target_z=z_cmd, target_yaw_deg=yaw_cmd, dt=dt)

        # 2. Camera rendering & AI perception
        raw_frame = self.camera.render_frame(state, wildfire_targets, frame_idx=int(sim_time * 5))
        telemetry = UAVTelemetry(
            latitude=state.latitude, longitude=state.longitude,
            altitude_agl=state.z, heading_deg=state.yaw_deg,
            gimbal_pitch_deg=state.gimbal_pitch_deg, gimbal_yaw_rel_deg=state.gimbal_yaw_rel_deg
        )
        _, event = self.ai_engine.process_frame(raw_frame, sim_time, telemetry)
        event["uav_id"] = self.uav_id
        self.last_detection_event = event

        # 3. Publish Telemetry via MQTT
        telem_payload = {
            "uav_id": self.uav_id,
            "timestamp": round(sim_time, 2),
            "lat": round(state.latitude, 6),
            "lon": round(state.longitude, 6),
            "x_m": round(state.x, 1),
            "y_m": round(state.y, 1),
            "alt_m": round(state.z, 1),
            "heading": round(state.yaw_deg, 1),
            "speed_ms": round(state.groundspeed, 1),
            "battery_pct": round(state.battery_percentage, 1),
            "mode": self.controller.mode.value
        }
        self.mqtt_client.publish_telemetry(telem_payload)

        # 4. Publish Detections if active
        if event["state"] in ["POSSIBLE_SMOKE", "SUSPECTED_FIRE", "CONFIRMED_FIRE", "HIGH_RISK"]:
            self.mqtt_client.publish_detection(event)

        return state, event


class FleetOrchestrator:
    """
    Coordinates a multi-UAV swarm with sector patrol assignments and central GCS telemetry.
    """

    def __init__(self, base_lat: float = 37.7749, base_lon: float = -122.4194, broker: Optional[MQTTBrokerRouter] = None):
        self.base_lat = base_lat
        self.base_lon = base_lon
        self.broker = broker or MQTTBrokerRouter()
        self.fleet: Dict[str, UAVAgent] = {}
        # Shared AI engine to optimize GPU VRAM and instant load
        self.shared_ai_engine = TemporalWildfireEngine(
            weights_path="D:/wildfire-detection/runs/detect/wildfire_yolo11n/weights/best.pt",
            conf_threshold=0.25
        )

    def initialize_standard_3uav_fleet(self):
        """
        Initializes standard 3-drone wildfire response formation:
        - UAV-01: Sector Alpha (West Forest Patrol)
        - UAV-02: Sector Beta (East Forest Patrol)
        - UAV-03: Quick Reaction Force (Standby at central staging point)
        """
        # UAV-01 (West Sector)
        uav1 = UAVAgent("UAV-01", self.base_lat, self.base_lon, initial_x=0.0, initial_y=0.0, broker=self.broker, ai_engine=self.shared_ai_engine)
        uav1.controller.generate_search_grid(area_width_m=400.0, area_height_m=500.0, lane_spacing_m=100.0)
        self.fleet["UAV-01"] = uav1

        # UAV-02 (East Sector)
        uav2 = UAVAgent("UAV-02", self.base_lat, self.base_lon, initial_x=600.0, initial_y=0.0, broker=self.broker, ai_engine=self.shared_ai_engine)
        uav2.controller.generate_search_grid(area_width_m=400.0, area_height_m=500.0, lane_spacing_m=100.0)
        uav2.controller.waypoints = [(x + 600.0, y, z) for (x, y, z) in uav2.controller.waypoints]
        self.fleet["UAV-02"] = uav2

        # UAV-03 (Standby QRF Base)
        uav3 = UAVAgent("UAV-03", self.base_lat, self.base_lon, initial_x=300.0, initial_y=50.0, initial_alt=80.0, broker=self.broker, ai_engine=self.shared_ai_engine)
        uav3.controller.mode = MissionMode.STANDBY
        self.fleet["UAV-03"] = uav3

        print(f"Initialized 3-UAV fleet: UAV-01 (Sector Alpha), UAV-02 (Sector Beta), UAV-03 (Standby QRF).")

    def step_fleet(self, wildfire_targets: List[Dict[str, float]], sim_time: float, dt: float = 0.2) -> Dict[str, Tuple[UAVState, dict]]:
        """
        Advances all fleet agents by one simulation step.
        """
        results = {}
        for uav_id, agent in self.fleet.items():
            state, event = agent.step(wildfire_targets, sim_time, dt=dt)
            results[uav_id] = (state, event)
        return results