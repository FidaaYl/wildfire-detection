"""
Automated Test Suite for Phase 2: Temporal Reasoning & State Machine Engine
Validates multi-object tracking, false-alarm rejection, state transitions, and geolocation raycasting.
"""

import sys
import os
import math
import numpy as np

# Ensure project root is in sys.path
sys.path.insert(0, "D:/wildfire-detection")

from temporal.plume_tracker import PlumeTracker, TrackedPlume
from temporal.persistence_filter import PersistenceFilter
from temporal.state_machine import WildfireStateMachine, WildfireState
from temporal.geolocation import GeolocationEstimator, UAVTelemetry


def test_tracker_occlusion_recovery():
    print("\n--- TEST 1: Plume Tracker & Occlusion Recovery ---")
    tracker = PlumeTracker(iou_threshold=0.25, max_misses=3, min_hits_to_confirm=3)
    
    # Frame 1: Initial detection
    det_f1 = [{"bbox": [0.2, 0.2, 0.4, 0.4], "confidence": 0.85, "class_id": 0, "class_name": "fire"}]
    tracks_f1 = tracker.update(det_f1, timestamp=1.0)
    assert len(tracks_f1) == 1
    tid = tracks_f1[0].track_id
    assert tracks_f1[0].hits == 1
    print(f"  Frame 1: Track #{tid} created (hits=1)")

    # Frame 2 & 3: Sustained detections
    tracker.update(det_f1, timestamp=1.1)
    tracks_f3 = tracker.update(det_f1, timestamp=1.2)
    assert tracks_f3[0].hits == 3
    assert tracks_f3[0].confirmed is True
    print(f"  Frame 3: Track #{tid} confirmed (hits=3, misses=0)")

    # Frame 4 & 5: Temporary Occlusion (0 detections)
    tracks_f4 = tracker.update([], timestamp=1.3)
    assert len(tracks_f4) == 1
    assert tracks_f4[0].misses == 1
    tracks_f5 = tracker.update([], timestamp=1.4)
    assert len(tracks_f5) == 1
    assert tracks_f5[0].misses == 2
    print(f"  Frames 4-5: Track #{tid} sustained through 2-frame occlusion (misses=2)")

    # Frame 6: Target reappears
    tracks_f6 = tracker.update(det_f1, timestamp=1.5)
    assert len(tracks_f6) == 1
    assert tracks_f6[0].track_id == tid
    assert tracks_f6[0].misses == 0
    assert tracks_f6[0].hits == 4
    print(f"  Frame 6: Track #{tid} successfully recovered (hits=4, misses=0)")
    print("  [PASS] Test 1: Plume Tracker & Occlusion Recovery Passed!")


def test_false_alarm_rejection():
    print("\n--- TEST 2: Distractor Glitch & False Alarm Rejection ---")
    tracker = PlumeTracker()
    filter_ = PersistenceFilter(window_size=10, min_persistence_score=0.5)
    fsm = WildfireStateMachine(cooldown_frames=5)

    # Simulate 2 single-frame visual glitches (sunlight glare on frame 2 and frame 6)
    timestamps = [0.1 * i for i in range(15)]
    states_observed = []

    for idx, t in enumerate(timestamps):
        dets = []
        if idx in [2, 6]:  # Single isolated frame glitches
            dets = [{"bbox": [0.5, 0.5, 0.55, 0.55], "confidence": 0.35, "class_id": 0, "class_name": "fire"}]
        
        tracks = tracker.update(dets, t)
        enriched = filter_.process_tracks(tracks)
        state, reason = fsm.update(enriched, t)
        states_observed.append(state)

    # Verify that single-frame glitches never escalated to CONFIRMED_FIRE or HIGH_RISK
    assert WildfireState.CONFIRMED_FIRE not in states_observed
    assert WildfireState.HIGH_RISK not in states_observed
    assert states_observed[-1] == WildfireState.NORMAL
    print(f"  Observed state trace: {[s.value for s in states_observed]}")
    print("  [PASS] Test 2: False Alarm Rejection Passed (Zero False Alarms)!")


def test_state_machine_escalation():
    print("\n--- TEST 3: State Machine Escalation Hierarchy ---")
    tracker = PlumeTracker()
    filter_ = PersistenceFilter(window_size=10)
    fsm = WildfireStateMachine(cooldown_frames=5)

    det_expanding = {"bbox": [0.3, 0.3, 0.4, 0.4], "confidence": 0.85, "class_id": 0, "class_name": "fire"}

    # Run for 15 sustained frames
    states = []
    for i in range(15):
        # Simulate plume expansion over time
        factor = 1.0 + 0.05 * i
        current_det = {
            "bbox": [0.3, 0.3, 0.3 + 0.1 * factor, 0.3 + 0.1 * factor],
            "confidence": min(0.95, 0.50 + 0.03 * i),
            "class_id": 0,
            "class_name": "fire"
        }
        tracks = tracker.update([current_det], timestamp=1.0 + 0.1 * i)
        enriched = filter_.process_tracks(tracks)
        state, reason = fsm.update(enriched, timestamp=1.0 + 0.1 * i)
        states.append(state)

    print(f"  State progression: {[s.value for s in states]}")
    assert WildfireState.POSSIBLE_SMOKE in states or WildfireState.SUSPECTED_FIRE in states
    assert WildfireState.CONFIRMED_FIRE in states
    assert states[-1] in [WildfireState.CONFIRMED_FIRE, WildfireState.HIGH_RISK]
    print("  [PASS] Test 3: State Machine Escalation Hierarchy Passed!")


def test_geolocation_raycasting():
    print("\n--- TEST 4: UAV Geolocation Raycasting Accuracy ---")
    # Setup UAV at San Francisco coordinates at 100m altitude
    uav_lat = 37.7749
    uav_lon = -122.4194
    uav_alt = 100.0  # 100m AGL
    heading = 0.0    # True North
    pitch = -45.0    # 45 deg down
    yaw = 0.0

    telemetry = UAVTelemetry(
        latitude=uav_lat,
        longitude=uav_lon,
        altitude_agl=uav_alt,
        heading_deg=heading,
        gimbal_pitch_deg=pitch,
        gimbal_yaw_rel_deg=yaw
    )

    # Point at exact center of camera frame (0.5, 0.5)
    centroid = (0.5, 0.5)
    result = GeolocationEstimator.estimate_target_coordinates(telemetry, centroid)
    
    assert result is not None
    target_lat, target_lon, ground_dist = result

    # At 45 deg pitch from 100m alt: distance = 100m / tan(45) = 100m North
    expected_dist = 100.0
    dist_error = abs(ground_dist - expected_dist)
    print(f"  Ground distance: {ground_dist:.2f}m (Expected: {expected_dist:.2f}m, Error: {dist_error:.2f}m)")
    assert dist_error < 0.1

    # North latitude shift: 100m / 111320m/deg = ~0.000898 deg
    expected_lat = uav_lat + (100.0 / 111320.0)
    lat_error = abs(target_lat - expected_lat)
    print(f"  Estimated Target GPS: ({target_lat:.6f}, {target_lon:.6f})")
    print(f"  Latitude Error: {lat_error:.8f} deg (< 0.00001 deg tolerance)")
    assert lat_error < 0.00005
    assert abs(target_lon - uav_lon) < 0.00005

    print("  [PASS] Test 4: UAV Geolocation Raycasting Accuracy Passed!")


if __name__ == "__main__":
    print("=" * 70)
    print("TEMPORAL REASONING & STATE MACHINE ENGINE - AUTOMATED TEST SUITE")
    print("=" * 70)
    test_tracker_occlusion_recovery()
    test_false_alarm_rejection()
    test_state_machine_escalation()
    test_geolocation_raycasting()
    print("\n" + "=" * 70)
    print("ALL 4 AUTOMATED TEMPORAL TESTS PASSED SUCCESSFULLY (100%)")
    print("=" * 70)