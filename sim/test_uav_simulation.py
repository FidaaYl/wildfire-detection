"""
Automated Test Suite for Phase 3: UAV Flight Dynamics, Autonomy, and Sensor Simulation
"""

import sys
import math
import numpy as np

# Ensure project root is in sys.path
sys.path.insert(0, "D:/wildfire-detection")

from sim.uav_dynamics import UAVDynamics, UAVState
from sim.mission_controller import MissionController, MissionMode
from sim.mavlink_bridge import MAVLinkBridge
from sim.camera_simulator import CameraSimulator


def test_uav_dynamics_and_battery():
    print("\n--- TEST 1: UAV Kinematics, Wind Drift & Battery Discharge ---")
    uav = UAVDynamics(initial_altitude=100.0, max_speed_ms=15.0)

    # Command forward North flight (vx=0, vy=12 m/s) for 50 steps (5.0 seconds)
    for _ in range(50):
        state = uav.step(target_vx=0.0, target_vy=12.0, target_z=100.0, target_yaw_deg=0.0, dt=0.1)

    print(f"  Final Position: x={state.x:.2f}m, y={state.y:.2f}m, z={state.z:.2f}m")
    print(f"  Groundspeed: {state.groundspeed:.2f} m/s | Airspeed: {state.airspeed:.2f} m/s")
    print(f"  Battery: {state.battery_percentage:.2f}% | Voltage: {state.battery_voltage:.2f}V | Current: {state.current_draw_amps:.1f}A")

    assert state.y > 40.0, "UAV should have traveled >40m North"
    assert abs(state.z - 100.0) < 2.0, "Altitude should remain stable near 100m"
    assert state.battery_percentage < 100.0, "Battery should discharge during flight"
    assert state.battery_voltage < 25.2, "Battery voltage should decrease"
    print("  [PASS] Test 1: UAV Kinematics & Battery Simulation Passed!")


def test_search_grid_generation():
    print("\n--- TEST 2: Boustrophedon Search Grid Coverage ---")
    controller = MissionController(patrol_altitude=100.0)
    wps = controller.generate_search_grid(area_width_m=800.0, area_height_m=600.0, lane_spacing_m=100.0)

    print(f"  Generated {len(wps)} waypoints for 800m x 600m coverage grid.")
    assert len(wps) >= 16, "Search grid should have at least 16 waypoints"
    assert controller.mode == MissionMode.PATROL_GRID
    assert wps[0][2] == 100.0, "Patrol altitude should match 100m"
    print("  [PASS] Test 2: Boustrophedon Search Grid Generation Passed!")


def test_threat_reaction_and_orbit():
    print("\n--- TEST 3: Autonomous Threat Reaction & Inspection Orbit ---")
    controller = MissionController(home_lat=37.7749, home_lon=-122.4194, patrol_altitude=100.0)
    controller.generate_search_grid(area_width_m=500.0, area_height_m=500.0, lane_spacing_m=100.0)

    # 1. Start in Patrol Grid
    uav_state = UAVState(x=50.0, y=50.0, z=100.0)
    vx, vy, vz_target, hdg, pitch = controller.update(uav_state, dt=0.1)
    assert controller.mode == MissionMode.PATROL_GRID
    print(f"  Mode 1: {controller.mode.value} (Commanded vx={vx:.1f}, vy={vy:.1f})")

    # 2. Trigger Threat Detection at 200m North, 200m East
    target_lat = 37.7749 + (200.0 / 111320.0)
    target_lon = -122.4194 + (200.0 / (111320.0 * math.cos(math.radians(37.7749))))
    controller.trigger_threat_inspection(target_lat, target_lon)
    assert controller.mode == MissionMode.INSPECTING
    print(f"  Mode 2: Threat Triggered -> {controller.mode.value}")

    # 3. Simulate UAV flying toward threat and entering orbit
    uav_state.x = 200.0
    uav_state.y = 170.0  # Within 30m of target (threat at 200, 200)
    vx, vy, vz_target, hdg, pitch = controller.update(uav_state, dt=0.1)
    
    assert controller.mode == MissionMode.ORBITING
    print(f"  Mode 3: Approached threat -> Transitioned to {controller.mode.value}")
    print(f"  Orbit Setpoints: Heading={hdg:.1f}*, Gimbal Pitch={pitch:.1f}*, Alt={vz_target:.1f}m")
    assert vz_target == 60.0, "Inspection altitude should descend to 60m"
    assert pitch < -30.0, "Gimbal should dynamically pitch down at wildfire target"
    print("  [PASS] Test 3: Autonomous Threat Reaction & Orbit Passed!")


def test_mavlink_packet_encoding():
    print("\n--- TEST 4: MAVLink Telemetry Serialization ---")
    bridge = MAVLinkBridge(system_id=1)
    state = UAVState(
        x=150.0, y=250.0, z=95.0,
        latitude=37.7765, longitude=-122.4180,
        vx=8.5, vy=6.2, vz=-0.2,
        yaw_deg=45.0, airspeed=10.5, groundspeed=10.2,
        battery_percentage=88.0, battery_voltage=24.5
    )

    pkt = bridge.generate_telemetry_packet(state, mission_mode="PATROL_GRID")

    assert pkt["uav_id"] == "UAV-01"
    assert pkt["heartbeat"]["msg_type"] == "HEARTBEAT"
    assert pkt["global_position"]["lat"] == 377765000  # degE7
    assert pkt["global_position"]["alt"] == 95000       # mm
    assert pkt["sys_status"]["battery_remaining"] == 88
    assert pkt["vfr_hud"]["heading"] == 45
    print(f"  Encoded MAVLink Packet: UAV_ID={pkt['uav_id']} | Mode={pkt['heartbeat']['custom_mode']} | GPS=[{pkt['global_position']['lat']/1e7}, {pkt['global_position']['lon']/1e7}] | Alt={pkt['global_position']['alt']/1000}m")
    print("  [PASS] Test 4: MAVLink Telemetry Serialization Passed!")


def test_camera_projection_geometry():
    print("\n--- TEST 5: Virtual Camera Pinhole Projection Geometry ---")
    cam = CameraSimulator(image_width=640, image_height=640, fov_horizontal_deg=62.0, fov_vertical_deg=48.0)

    # Place UAV at (0, 0, 100m alt), heading North (0 deg), gimbal pitch -45 deg (looking 100m forward)
    uav_state = UAVState(x=0.0, y=0.0, z=100.0, yaw_deg=0.0, gimbal_pitch_deg=-45.0, gimbal_yaw_rel_deg=0.0)

    # Place wildfire target exactly at (0, 100m, 0) -> Ground intersection point
    targets = [{"x": 0.0, "y": 100.0, "radius_m": 10.0, "type": "fire"}]
    frame = cam.render_frame(uav_state, targets, frame_idx=0)

    assert frame.shape == (640, 640, 3)
    # Check that fire color (orange/yellow BGR: high R and G) is present near the center of the frame (320, 320)
    center_roi = frame[300:340, 300:340]
    has_fire_pixel = np.any((center_roi[:, :, 2] > 180) & (center_roi[:, :, 1] > 80))
    print(f"  Rendered Frame Size: {frame.shape} | Fire Target Projected Near Principal Point: {has_fire_pixel}")
    assert has_fire_pixel, "Fire target should project near image center under 45-deg pitch at 100m ground distance"
    print("  [PASS] Test 5: Virtual Camera Pinhole Projection Geometry Passed!")


if __name__ == "__main__":
    print("=" * 70)
    print("PHASE 3: UAV SIMULATION & AUTONOMOUS FLIGHT CONTROLLER TEST SUITE")
    print("=" * 70)
    test_uav_dynamics_and_battery()
    test_search_grid_generation()
    test_threat_reaction_and_orbit()
    test_mavlink_packet_encoding()
    test_camera_projection_geometry()
    print("\n" + "=" * 70)
    print("ALL 5 PHASE 3 SIMULATION TESTS PASSED SUCCESSFULLY (100%)")
    print("=" * 70)