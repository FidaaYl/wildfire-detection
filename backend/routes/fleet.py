"""
Fleet Telemetry and Command Endpoints
"""

from fastapi import APIRouter, Depends, HTTPException
from sqlalchemy.orm import Session
from typing import List, Dict, Any
import json
import time

from backend.database import get_db
from backend.models import TelemetryRecord, FleetCommandRecord
from backend.schemas import TelemetryOut, CommandDispatchIn, CommandDispatchOut
from net.mqtt_client import MQTTMessage

router = APIRouter(prefix="/api/fleet", tags=["Fleet Management"])


@router.get("/status", response_model=List[TelemetryOut])
def get_fleet_status(db: Session = Depends(get_db)):
    """
    Returns the latest telemetry snapshot for each active UAV in the fleet.
    """
    # Fetch distinct UAV IDs
    uav_ids = [r[0] for r in db.query(TelemetryRecord.uav_id).distinct().all()]
    latest_records = []

    for uid in uav_ids:
        latest = (
            db.query(TelemetryRecord)
            .filter_by(uav_id=uid)
            .order_by(TelemetryRecord.id.desc())
            .first()
        )
        if latest:
            latest_records.append(latest)

    return latest_records


@router.get("/telemetry/{uav_id}", response_model=List[TelemetryOut])
def get_uav_telemetry_history(uav_id: str, limit: int = 100, db: Session = Depends(get_db)):
    """
    Returns the historical flight path trail for a specific UAV.
    """
    records = (
        db.query(TelemetryRecord)
        .filter_by(uav_id=uav_id)
        .order_by(TelemetryRecord.id.desc())
        .limit(limit)
        .all()
    )
    return list(reversed(records))


@router.post("/dispatch", response_model=CommandDispatchOut)
def dispatch_fleet_command(cmd: CommandDispatchIn, db: Session = Depends(get_db)):
    """
    Dispatches a flight command (DISPATCH_INSPECT, RESUME_PATROL, RTL) to a UAV via MQTT.
    """
    from backend.main import mqtt_broker  # Global MQTT broker instance

    # 1. Save command record
    record = FleetCommandRecord(
        target_uav_id=cmd.target_uav_id,
        action=cmd.action,
        parameters_json=json.dumps(cmd.dict()),
        status="DISPATCHED"
    )
    db.add(record)
    db.commit()
    db.refresh(record)

    # 2. Publish command over MQTT downlink
    if mqtt_broker:
        mqtt_msg = MQTTMessage(
            topic=f"uav/{cmd.target_uav_id}/command",
            payload=cmd.dict()
        )
        mqtt_broker.publish(mqtt_msg)

    return CommandDispatchOut(
        command_id=record.id,
        target_uav_id=record.target_uav_id,
        action=record.action,
        status=record.status,
        dispatched_at=record.dispatched_at
    )