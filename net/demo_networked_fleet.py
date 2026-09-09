"""
Live Networked UAV Fleet Demonstration
Streams real-time MAVLink telemetry and AI detection events across MQTT broker and WebSocket gateway.
"""

import sys
import os
import json
import time
import math

# Ensure project root is in sys.path
sys.path.insert(0, "D:/wildfire-detection")

from sim.uav_dynamics import UAVDynamics, UAVState
from sim.mission_controller import MissionController, MissionMode
from sim.camera_simulator import CameraSimulator
from net.mqtt_client import MQTTBrokerRouter, UAVMQTTClient
from net.network_channel import NetworkChannelSimulator
from net.store_and_forward import StoreAndForwardBuffer
from net.websocket_gateway import WebSocketGateway
from temporal.temporal_pipeline import TemporalWildfireEngine
from temporal.geolocation import UAVTelemetry


def run_networked_fleet_demo(steps: int = 50):
    print("=" * 75)
    print("PHASE 4: LIVE NETWORKED UAV FLEET TELEMETRY & EVENT STREAMING")
    print("=" * 75)

    output_dir = "D:/wildfire-detection/results/network_demo"
    os.makedirs(output_dir, exist_ok=True)

    # 1. Initialize Central GCS Broker and WebSocket Gateway
    broker = MQTTBrokerRouter()
    ws_gateway = WebSocketGateway(broker=broker)
    rf_channel = NetworkChannelSimulator(mean_latency_ms=50.0, latency_jitter_ms=15.0, packet_loss_rate=0.04)

    # Connect simulated web dashboard listener
    dashboard_feed = []
    ws_gateway.register_client(lambda payload: dashboard_feed.append(payload))
    print("Central GCS MQTT Broker and WebSocket Gateway Active.")

    # 2. Initialize UAV Onboard Systems
    uav_id = "UAV-01"
    uav_client = UAVMQTTClient(uav_id=uav_id, broker=broker)
    buffer = StoreAndForwardBuffer(max_capacity=500)

    uav = UAVDynamics(base_latitude=37.7749, base_longitude=-122.4194, initial_altitude=100.0)
    controller = MissionController(home_lat=37.7749, home_lon=-122.4194, patrol_altitude=100.0)
    controller.generate_search_grid(area_width_m=400.0, area_height_m=400.0, lane_spacing_m=100.0)
    
    camera = CameraSimulator()
    weights_path = "D:/wildfire-detection/runs/detect/wildfire_yolo11n/weights/best.pt"
    ai_engine = TemporalWildfireEngine(weights_path=weights_path, conf_threshold=0.30)

    wildfire_targets = [{"x": 150.0, "y": 180.0, "radius_m": 12.0, "type": "fire"}]

    print(f"UAV '{uav_id}' initialized with onboard AI, store-and-forward buffer, and MQTT telemetry link.")
    print("-" * 75)

    stream_log = []

    for step in range(steps):
        sim_time = step * 0.2

        # A. Flight Guidance & Dynamics
        vx, vy, z, yaw, pitch = controller.update(uav.state, dt=0.2)
        uav.state.gimbal_pitch_deg = pitch
        state = uav.step(target_vx=vx, target_vy=vy, target_z=z, target_yaw_deg=yaw, dt=0.2)

        # B. Camera & AI Perception
        raw_frame = camera.render_frame(state, wildfire_targets, frame_idx=step)
        telemetry = UAVTelemetry(
            latitude=state.latitude, longitude=state.longitude,
            altitude_agl=state.z, heading_deg=state.yaw_deg,
            gimbal_pitch_deg=state.gimbal_pitch_deg, gimbal_yaw_rel_deg=0.0
        )
        _, event = ai_engine.process_frame(raw_frame, sim_time, telemetry)

        # C. Telemetry Packet
        telem_payload = {
            "uav_id": uav_id,
            "timestamp": round(sim_time, 2),
            "lat": round(state.latitude, 6),
            "lon": round(state.longitude, 6),
            "alt_m": round(state.z, 1),
            "heading": round(state.yaw_deg, 1),
            "speed_ms": round(state.groundspeed, 1),
            "battery_pct": round(state.battery_percentage, 1),
            "mode": controller.mode.value
        }

        # D. Publish via RF Channel
        uav_client.publish_telemetry(telem_payload)

        # E. Publish AI Detection / Alert if threat present
        if event["state"] in ["POSSIBLE_SMOKE", "SUSPECTED_FIRE", "CONFIRMED_FIRE"]:
            uav_client.publish_detection(event)
            if event["state"] == "CONFIRMED_FIRE":
                uav_client.publish_alert({"uav_id": uav_id, "alert": "CONFIRMED_WILDFIRE", "threat_level": "CRITICAL"})

        stream_log.append({
            "step": step,
            "telemetry": telem_payload,
            "ai_state": event["state"],
            "dashboard_events_received": len(dashboard_feed)
        })

        if step % 10 == 0:
            print(f"  Step {step:02d} | UAV [{state.latitude:.5f}, {state.longitude:.5f}] | Alt: {state.z:.0f}m | Bat: {state.battery_percentage:.1f}% | AI: {event['state']:<14} | WS Feed: {len(dashboard_feed)} events")

    # Export Log
    log_path = os.path.join(output_dir, "network_stream_log.json")
    with open(log_path, "w") as f:
        json.dump(stream_log, f, indent=2)

    print("\n" + "=" * 75)
    print("NETWORKED FLEET DEMO COMPLETED SUCCESSFULLY!")
    print(f"Total WebSocket Events Broadcasted to Dashboard: {len(dashboard_feed)}")
    print(f"Network Stream Log exported to: {log_path}")
    print("=" * 75)


if __name__ == "__main__":
    run_networked_fleet_demo(steps=40)