"""
Automated Test Suite for Phase 6: Central Backend & Data Platform
Tests FastAPI endpoints, database ORM operations, command dispatches, and analytics.
"""

import sys
import os
import json
import time

# Ensure project root is in sys.path
sys.path.insert(0, "D:/wildfire-detection")

from fastapi.testclient import TestClient
from backend.main import app, mqtt_broker
from backend.database import SessionLocal, engine, Base
from backend.models import TelemetryRecord, WildfireIncidentRecord, FleetCommandRecord
from net.mqtt_client import MQTTMessage


def test_database_and_api_endpoints():
    print("\n" + "=" * 70)
    print("PHASE 6: CENTRAL BACKEND & DATA PLATFORM INTEGRATION TEST SUITE")
    print("=" * 70)

    # 1. Initialize Tables
    Base.metadata.create_all(bind=engine)
    client = TestClient(app)

    # Clean existing test data
    db = SessionLocal()
    db.query(TelemetryRecord).delete()
    db.query(WildfireIncidentRecord).delete()
    db.query(FleetCommandRecord).delete()
    db.commit()

    # --- TEST 1: Root & System Info ---
    print("\n--- TEST 1: Root & Health Check Endpoint ---")
    resp = client.get("/")
    assert resp.status_code == 200
    assert resp.json()["status"] == "ONLINE"
    print(f"  Root Response: {resp.json()}")
    print("  [PASS] Test 1: Health Check Passed!")

    # --- TEST 2: Ingest Telemetry & Query Fleet Status ---
    print("\n--- TEST 2: Fleet Telemetry & History Endpoints ---")
    t1 = TelemetryRecord(
        uav_id="UAV-01", timestamp=10.0, latitude=37.7750, longitude=-122.4190,
        altitude_m=100.0, heading_deg=45.0, speed_ms=12.0, battery_pct=95.0, mode="PATROL_GRID"
    )
    t2 = TelemetryRecord(
        uav_id="UAV-02", timestamp=10.0, latitude=37.7780, longitude=-122.4140,
        altitude_m=100.0, heading_deg=90.0, speed_ms=12.0, battery_pct=93.0, mode="PATROL_GRID"
    )
    t3 = TelemetryRecord(
        uav_id="UAV-03", timestamp=10.0, latitude=37.7760, longitude=-122.4170,
        altitude_m=80.0, heading_deg=0.0, speed_ms=0.0, battery_pct=98.0, mode="STANDBY"
    )
    db.add_all([t1, t2, t3])
    db.commit()

    resp = client.get("/api/fleet/status")
    assert resp.status_code == 200
    status_data = resp.json()
    assert len(status_data) == 3
    print(f"  Active Fleet Status: {len(status_data)} UAVs returned.")
    for u in status_data:
        print(f"    -> {u['uav_id']}: Pos=[{u['latitude']}, {u['longitude']}] | Bat={u['battery_pct']}% | Mode={u['mode']}")

    resp_hist = client.get("/api/fleet/telemetry/UAV-01")
    assert resp_hist.status_code == 200
    assert len(resp_hist.json()) >= 1
    print("  [PASS] Test 2: Fleet Telemetry & History Query Passed!")

    # --- TEST 3: Incident Endpoints & Multi-Drone Fusion ---
    print("\n--- TEST 3: Wildfire Incident Endpoints ---")
    inc1 = WildfireIncidentRecord(
        incident_id="INC-001",
        latitude=37.7765,
        longitude=-122.4175,
        state="CONFIRMED_FIRE",
        reporting_uavs=json.dumps(["UAV-01", "UAV-03"]),
        fused_confidence=0.91,
        multi_view_verified=True,
        total_observations=12,
        first_detected=5.0,
        last_updated=15.0
    )
    db.add(inc1)
    db.commit()

    resp = client.get("/api/incidents")
    assert resp.status_code == 200
    incidents = resp.json()
    assert len(incidents) == 1
    assert incidents[0]["incident_id"] == "INC-001"
    assert incidents[0]["multi_view_verified"] is True
    assert "UAV-01" in incidents[0]["reporting_uavs"]
    print(f"  Incident Listing: Found {incidents[0]['incident_id']} (State: {incidents[0]['state']}, Drones: {incidents[0]['reporting_uavs']}, Conf: {incidents[0]['fused_confidence']})")

    resp_detail = client.get("/api/incidents/INC-001")
    assert resp_detail.status_code == 200
    assert resp_detail.json()["incident_id"] == "INC-001"
    print("  [PASS] Test 3: Wildfire Incident Endpoints Passed!")

    # --- TEST 4: Command Dispatching API ---
    print("\n--- TEST 4: Fleet Command Dispatching Endpoint ---")
    dispatched_messages = []
    mqtt_broker.subscribe("uav/+/command", lambda m: dispatched_messages.append(m))

    payload = {
        "target_uav_id": "UAV-03",
        "action": "DISPATCH_INSPECT",
        "target_lat": 37.7765,
        "target_lon": -122.4175,
        "reason": "Threat confirmation requested"
    }
    resp = client.post("/api/fleet/dispatch", json=payload)
    assert resp.status_code == 200
    cmd_res = resp.json()
    assert cmd_res["target_uav_id"] == "UAV-03"
    assert cmd_res["status"] == "DISPATCHED"

    assert len(dispatched_messages) >= 1
    print(f"  Command Dispatched via API: ID={cmd_res['command_id']} -> Dispatched to MQTT topic uav/UAV-03/command")
    print("  [PASS] Test 4: Command Dispatching API Passed!")

    # --- TEST 5: System Analytics Endpoint ---
    print("\n--- TEST 5: System Statistics Endpoint ---")
    resp = client.get("/api/system/stats")
    assert resp.status_code == 200
    stats = resp.json()
    assert stats["active_incidents_count"] == 1
    assert stats["confirmed_fires_count"] == 1
    assert stats["average_battery_pct"] > 90.0
    print(f"  System Analytics: Active Incidents={stats['active_incidents_count']} | Confirmed Fires={stats['confirmed_fires_count']} | Avg Battery={stats['average_battery_pct']}% | Total Records={stats['total_telemetry_records']}")
    print("  [PASS] Test 5: System Analytics Passed!")

    db.close()
    print("\n" + "=" * 70)
    print("ALL 5 BACKEND INTEGRATION TESTS PASSED SUCCESSFULLY (100%)")
    print("=" * 70)


if __name__ == "__main__":
    test_database_and_api_endpoints()