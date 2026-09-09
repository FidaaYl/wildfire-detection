"""
Automated Test Suite for Phase 5: Multi-UAV Swarm Coordination & Dispatch
Validates fleet orchestration, spatial correlation, multi-view fusion, and autonomous dispatching.
"""

import sys
import math
import json

# Ensure project root is in sys.path
sys.path.insert(0, "D:/wildfire-detection")

from net.mqtt_client import MQTTBrokerRouter, MQTTMessage
from swarm.fleet_orchestrator import FleetOrchestrator
from swarm.target_correlator import MultiUAVTargetCorrelator
from swarm.swarm_dispatcher import SwarmDispatcher


def test_fleet_initialization_and_sectors():
    print("\n--- TEST 1: Fleet Initialization & Sector Allocation ---")
    broker = MQTTBrokerRouter()
    orchestrator = FleetOrchestrator(base_lat=37.7749, base_lon=-122.4194, broker=broker)
    orchestrator.initialize_standard_3uav_fleet()

    assert len(orchestrator.fleet) == 3, "Fleet should contain exactly 3 UAV agents"
    assert "UAV-01" in orchestrator.fleet
    assert "UAV-02" in orchestrator.fleet
    assert "UAV-03" in orchestrator.fleet

    uav1 = orchestrator.fleet["UAV-01"]
    uav2 = orchestrator.fleet["UAV-02"]
    uav3 = orchestrator.fleet["UAV-03"]

    print(f"  UAV-01: Sector Alpha (Init X={uav1.dynamics.state.x:.0f}m, Waypoints={len(uav1.controller.waypoints)})")
    print(f"  UAV-02: Sector Beta  (Init X={uav2.dynamics.state.x:.0f}m, Waypoints={len(uav2.controller.waypoints)})")
    print(f"  UAV-03: Standby QRF  (Init X={uav3.dynamics.state.x:.0f}m, Alt={uav3.dynamics.state.z:.0f}m)")

    assert uav1.dynamics.state.x != uav2.dynamics.state.x, "Sectors must not overlap starting positions"
    print("  [PASS] Test 1: Fleet Initialization & Sector Partitioning Passed!")


def test_spatial_correlation_and_multiview():
    print("\n--- TEST 2: Multi-UAV Spatial Correlation & Multi-View Fusion ---")
    correlator = MultiUAVTargetCorrelator(cluster_radius_m=60.0)

    fire_lat = 37.7760
    fire_lon = -122.4180

    # 1. UAV-01 observes fire
    inc1, is_new1 = correlator.ingest_detection(
        uav_id="UAV-01", target_lat=fire_lat, target_lon=fire_lon,
        confidence=0.65, state="POSSIBLE_SMOKE", timestamp=10.0
    )
    assert is_new1 is True
    assert inc1.incident_id == "INC-001"
    assert len(inc1.reporting_uavs) == 1
    print(f"  Observation 1 (UAV-01): Created {inc1.incident_id} at ({inc1.latitude:.5f}, {inc1.longitude:.5f})")

    # 2. UAV-02 observes the SAME fire from 15m away
    uav2_lat = fire_lat + (10.0 / 111320.0)
    uav2_lon = fire_lon + (10.0 / (111320.0 * math.cos(math.radians(fire_lat))))
    
    inc2, is_new2 = correlator.ingest_detection(
        uav_id="UAV-02", target_lat=uav2_lat, target_lon=uav2_lon,
        confidence=0.75, state="SUSPECTED_FIRE", timestamp=10.5
    )

    assert is_new2 is False, "Should be fused into existing incident INC-001"
    assert inc2.incident_id == "INC-001"
    assert inc2.reporting_uavs == {"UAV-01", "UAV-02"}
    assert inc2.multi_view_verified is True
    assert inc2.state == "CONFIRMED_FIRE", "Multi-view observation should elevate state to CONFIRMED_FIRE"
    print(f"  Observation 2 (UAV-02): Fused into {inc2.incident_id} (Drones: {inc2.reporting_uavs}, MultiView: {inc2.multi_view_verified})")
    print("  [PASS] Test 2: Spatial Correlation & Multi-View Fusion Passed!")


def test_distinct_wildfire_separation():
    print("\n--- TEST 3: Distinct Wildfire Incident Separation ---")
    correlator = MultiUAVTargetCorrelator(cluster_radius_m=60.0)

    # Fire A at (37.7750, -122.4180)
    inc_a, is_new_a = correlator.ingest_detection(
        uav_id="UAV-01", target_lat=37.7750, target_lon=-122.4180,
        confidence=0.70, state="SUSPECTED_FIRE", timestamp=5.0
    )

    # Fire B located 350 meters away North-East
    fire_b_lat = 37.7750 + (250.0 / 111320.0)
    fire_b_lon = -122.4180 + (250.0 / (111320.0 * math.cos(math.radians(37.7750))))

    inc_b, is_new_b = correlator.ingest_detection(
        uav_id="UAV-02", target_lat=fire_b_lat, target_lon=fire_b_lon,
        confidence=0.68, state="SUSPECTED_FIRE", timestamp=5.2
    )

    assert is_new_b is True, "Distant wildfire should generate a new distinct incident"
    assert inc_a.incident_id != inc_b.incident_id
    assert len(correlator.incidents) == 2
    print(f"  Incident 1: {inc_a.incident_id} | Incident 2: {inc_b.incident_id} (Distance: {correlator.calculate_ground_distance(inc_a.latitude, inc_a.longitude, inc_b.latitude, inc_b.longitude):.1f}m)")
    print("  [PASS] Test 3: Distinct Wildfire Separation Passed!")


def test_autonomous_swarm_dispatcher():
    print("\n--- TEST 4: Autonomous Swarm Dispatcher & QRF Intercept ---")
    broker = MQTTBrokerRouter()
    dispatcher = SwarmDispatcher(broker=broker)

    received_commands = []
    broker.subscribe("uav/+/command", lambda msg: received_commands.append((msg.topic, json.loads(msg.payload))))

    # Simulate fleet telemetry updates
    broker.publish(MQTTMessage("uav/UAV-01/telemetry", {"uav_id": "UAV-01", "lat": 37.7750, "lon": -122.4190, "alt": 100.0}))
    broker.publish(MQTTMessage("uav/UAV-02/telemetry", {"uav_id": "UAV-02", "lat": 37.7790, "lon": -122.4150, "alt": 100.0}))
    broker.publish(MQTTMessage("uav/UAV-03/telemetry", {"uav_id": "UAV-03", "lat": 37.7760, "lon": -122.4170, "alt": 80.0}))

    # UAV-01 detects a new fire
    detection_payload = {
        "uav_id": "UAV-01",
        "state": "SUSPECTED_FIRE",
        "timestamp": 12.0,
        "plumes": [
            {"target_lat": 37.7765, "target_lon": -122.4175, "ema_confidence": 0.72}
        ]
    }
    broker.publish(MQTTMessage("uav/UAV-01/detections", detection_payload))

    # Check that commands were issued
    assert len(received_commands) == 2, f"Expected 2 dispatched commands, got {len(received_commands)}"
    
    # 1. Command to UAV-03 (DISPATCH_INSPECT)
    dispatch_topic, dispatch_cmd = received_commands[0]
    assert dispatch_topic == "uav/UAV-03/command"
    assert dispatch_cmd["action"] == "DISPATCH_INSPECT"

    # 2. Command to UAV-01 (RESUME_PATROL)
    resume_topic, resume_cmd = received_commands[1]
    assert resume_topic == "uav/UAV-01/command"
    assert resume_cmd["action"] == "RESUME_PATROL"

    print(f"  Dispatched: {dispatch_topic} -> {dispatch_cmd['action']} (Target: [{dispatch_cmd['target_lat']:.4f}, {dispatch_cmd['target_lon']:.4f}])")
    print(f"  Dispatched: {resume_topic} -> {resume_cmd['action']}")
    print("  [PASS] Test 4: Autonomous Swarm Dispatcher Passed!")


if __name__ == "__main__":
    print("=" * 70)
    print("PHASE 5: MULTI-UAV SWARM COORDINATION & DISPATCH TEST SUITE")
    print("=" * 70)
    test_fleet_initialization_and_sectors()
    test_spatial_correlation_and_multiview()
    test_distinct_wildfire_separation()
    test_autonomous_swarm_dispatcher()
    print("\n" + "=" * 70)
    print("ALL 4 SWARM COORDINATION TESTS PASSED SUCCESSFULLY (100%)")
    print("=" * 70)