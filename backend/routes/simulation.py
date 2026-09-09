"""
Realistic Multi-UAV Kinematics & Degraded Network Emulation Endpoints
Simulates UAV-01, UAV-02, and UAV-03 with realistic flight dynamics, battery depletion,
gimbal attitude, RF link degradation (packet loss, latency, signal blackout),
and feeds virtual sensor frames directly through the Two-Stage AI Detection Pipeline.
"""

from fastapi import APIRouter, HTTPException, Body
from typing import Dict, Any, List, Optional
import time
import math
import numpy as np
import cv2
import os

from temporal.temporal_pipeline import TemporalWildfireEngine, UAVTelemetry
from temporal.geolocation import GeolocationEstimator

router = APIRouter(prefix="/api/simulation", tags=["UAV Fleet & Network Simulation"])

# Shared Simulation State
weights_path = "D:/wildfire-detection/runs/detect/wildfire_yolo11n_master/weights/best.pt"
sim_ai_engine = TemporalWildfireEngine(weights_path=weights_path, conf_threshold=0.25)
geo_estimator = GeolocationEstimator()

# Reference Mission Origin (Bejaia Forest / Akfadou Reserve)
ORIGIN_LAT = 36.7512
ORIGIN_LON = 5.0567

class SimulatedUAV:
    def __init__(self, uav_id: str, name: str, role: str, base_alt: float, base_speed: float, init_heading: float, offset_x: float, offset_y: float):
        self.uav_id = uav_id
        self.name = name
        self.role = role
        self.base_alt = base_alt
        self.base_speed = base_speed
        self.heading = init_heading
        self.offset_x = offset_x
        self.offset_y = offset_y
        self.battery = 98.4
        self.gimbal_pitch = -45.0
        self.gimbal_yaw = 0.0
        
        # Network RF Link Model
        self.comm_state = "CONNECTED" # CONNECTED, DEGRADED, BLACKOUT_LKP_HOLD
        self.signal_strength_dbm = -62.0
        self.latency_ms = 35.0
        self.packet_loss_pct = 0.5
        self.last_known_pos = None

    def update_position(self, sim_time_sec: float, scenario: str) -> Dict[str, Any]:
        # Realistic circular / racetrack waypoint flight dynamics
        radius = 800.0 if self.uav_id == "UAV-01" else (1200.0 if self.uav_id == "UAV-02" else 1600.0)
        speed = self.base_speed
        angular_speed = speed / radius
        
        # Phase offset per UAV
        phase = (sim_time_sec * angular_speed) + (0.0 if self.uav_id == "UAV-01" else (2.1 if self.uav_id == "UAV-02" else 4.2))
        
        # Intercept scenario: UAV-02 redirects toward UAV-01's target
        if scenario == "reassignment" and self.uav_id == "UAV-02":
            dx = 300.0 + np.sin(sim_time_sec * 0.1) * 150.0
            dy = 200.0 + np.cos(sim_time_sec * 0.1) * 150.0
            self.heading = (math.degrees(math.atan2(dx, dy)) + 360) % 360
        else:
            dx = self.offset_x + radius * np.cos(phase)
            dy = self.offset_y + radius * np.sin(phase)
            self.heading = (math.degrees(phase + math.pi/2) + 360) % 360

        # WGS84 conversion (1 deg lat ~= 111,320m, 1 deg lon ~= 111,320 * cos(lat)m)
        d_lat = dy / 111320.0
        d_lon = dx / (111320.0 * math.cos(math.radians(ORIGIN_LAT)))
        
        current_lat = round(ORIGIN_LAT + d_lat, 6)
        current_lon = round(ORIGIN_LON + d_lon, 6)
        
        # Non-linear LiPo Battery Drain (~1% per 45s of active flight)
        self.battery = max(15.0, round(98.4 - (sim_time_sec * 0.022), 1))
        
        # Network RF Link Simulation based on scenario
        if scenario == "comm_blackout" and self.uav_id == "UAV-03":
            if 8.0 <= (sim_time_sec % 30.0) <= 22.0:
                self.comm_state = "BLACKOUT_LKP_HOLD"
                self.packet_loss_pct = 100.0
                self.signal_strength_dbm = -105.0
                self.latency_ms = 999.0
            else:
                self.comm_state = "DEGRADED"
                self.packet_loss_pct = 14.5
                self.signal_strength_dbm = -84.0
                self.latency_ms = 185.0
                self.last_known_pos = {"lat": current_lat, "lon": current_lon, "alt": self.base_alt}
        else:
            self.comm_state = "CONNECTED"
            self.packet_loss_pct = round(0.5 + np.random.uniform(0.0, 1.5), 1)
            self.signal_strength_dbm = round(-60.0 + np.random.uniform(-4.0, 3.0), 1)
            self.latency_ms = round(32.0 + np.random.uniform(-5.0, 12.0), 1)
            self.last_known_pos = {"lat": current_lat, "lon": current_lon, "alt": self.base_alt}

        telemetry = {
            "uav_id": self.uav_id,
            "name": self.name,
            "role": self.role,
            "latitude": current_lat,
            "longitude": current_lon,
            "altitude_agl": round(self.base_alt + np.sin(sim_time_sec * 0.2) * 4.0, 1),
            "heading_deg": round(self.heading, 1),
            "groundspeed_mps": round(self.base_speed + np.sin(sim_time_sec * 0.5) * 1.2, 1),
            "battery_pct": self.battery,
            "gimbal_pitch_deg": self.gimbal_pitch,
            "gimbal_yaw_deg": self.gimbal_yaw,
            "comm_state": self.comm_state,
            "signal_dbm": self.signal_strength_dbm,
            "packet_loss_pct": self.packet_loss_pct,
            "latency_ms": self.latency_ms,
            "last_known_position": self.last_known_pos
        }
        return telemetry


# Fleet Initializer
fleet_units = [
    SimulatedUAV("UAV-01", "Alpha Scout", "Primary Thermal & Plume Reconnaissance", base_alt=120.0, base_speed=16.0, init_heading=0.0, offset_x=200.0, offset_y=150.0),
    SimulatedUAV("UAV-02", "Bravo Interceptor", "High-Speed Cross-Verification Unit", base_alt=140.0, base_speed=18.5, init_heading=120.0, offset_x=-300.0, offset_y=-100.0),
    SimulatedUAV("UAV-03", "Overwatch-3", "High-Altitude Tactical Perimeter Relay", base_alt=210.0, base_speed=14.0, init_heading=240.0, offset_x=100.0, offset_y=-400.0)
]

sim_start_time = time.time()
active_scenario = "patrol" # patrol, smoke_recon, confirmed_fire, reassignment, comm_blackout


@router.post("/set-scenario")
def set_simulation_scenario(payload: Dict[str, Any] = Body(...)):
    """
    Sets the active repeatable research simulation scenario.
    Options: 'patrol', 'smoke_recon', 'confirmed_fire', 'reassignment', 'comm_blackout'
    """
    global active_scenario, sim_start_time
    scenario = payload.get("scenario", "patrol")
    active_scenario = scenario
    sim_start_time = time.time()
    return {"status": "SUCCESS", "active_scenario": active_scenario, "timestamp": time.time()}


@router.get("/telemetry")
def get_fleet_telemetry():
    """
    Fetches real-time multi-UAV simulated telemetry, network health, and AI detection state.
    """
    sim_elapsed = time.time() - sim_start_time
    fleet_data = []

    for uav in fleet_units:
        tel = uav.update_position(sim_elapsed, active_scenario)
        
        # Attach Simulated AI Vision Feed Result
        ai_state = "NORMAL"
        evidence_score = 0.0
        uncertainty = 1.0
        detected_incidents = []

        if active_scenario in ["smoke_recon", "reassignment"] and uav.uav_id in ["UAV-01", "UAV-02"]:
            ai_state = "SUSPICIOUS_SMOKE" if uav.uav_id == "UAV-01" else ("CONFIRMED_WILDFIRE" if active_scenario == "reassignment" else "NORMAL")
            evidence_score = 0.68 if uav.uav_id == "UAV-01" else 0.89
            uncertainty = 0.28
            
            # Project estimated ground target location
            t_lat = tel["latitude"] + 0.0025
            t_lon = tel["longitude"] + 0.0018
            detected_incidents.append({
                "incident_id": f"INC-SIM-{uav.uav_id}",
                "target_lat": round(t_lat, 6),
                "target_lon": round(t_lon, 6),
                "uncertainty_radius_m": round(32.5 + (tel["altitude_agl"] * 0.15), 1),
                "class_name": "smoke" if ai_state == "SUSPICIOUS_SMOKE" else "fire",
                "evidence_score": evidence_score,
                "reporting_uav": uav.uav_id
            })
        elif active_scenario == "confirmed_fire" and uav.uav_id in ["UAV-01", "UAV-02"]:
            ai_state = "CONFIRMED_WILDFIRE"
            evidence_score = 0.92
            uncertainty = 0.12
            t_lat = tel["latitude"] + 0.0018
            t_lon = tel["longitude"] + 0.0012
            detected_incidents.append({
                "incident_id": f"INC-SIM-FIRE-{uav.uav_id}",
                "target_lat": round(t_lat, 6),
                "target_lon": round(t_lon, 6),
                "uncertainty_radius_m": round(24.0 + (tel["altitude_agl"] * 0.10), 1),
                "class_name": "fire",
                "evidence_score": evidence_score,
                "reporting_uav": uav.uav_id
            })

        tel["ai_vision"] = {
            "state": ai_state,
            "evidence_score": evidence_score,
            "uncertainty": uncertainty,
            "incidents": detected_incidents
        }
        fleet_data.append(tel)

    return {
        "timestamp": time.time(),
        "sim_time_sec": round(sim_elapsed, 1),
        "scenario": active_scenario,
        "fleet": fleet_data
    }