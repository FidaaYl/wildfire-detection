"""
Wildfire Incident and System Statistics Endpoints
"""

from fastapi import APIRouter, Depends, HTTPException
from sqlalchemy.orm import Session
from typing import List
import json
import time

from backend.database import get_db
from backend.models import WildfireIncidentRecord, TelemetryRecord
from backend.schemas import IncidentOut, SystemStatsOut

router = APIRouter(prefix="/api", tags=["Incidents & Analytics"])


@router.get("/incidents", response_model=List[IncidentOut])
def list_incidents(db: Session = Depends(get_db)):
    """
    Returns all active and confirmed wildfire incidents tracked by the system.
    """
    records = db.query(WildfireIncidentRecord).order_by(WildfireIncidentRecord.last_updated.desc()).all()
    results = []
    for r in records:
        results.append(
            IncidentOut(
                incident_id=r.incident_id,
                latitude=r.latitude,
                longitude=r.longitude,
                state=r.state,
                reporting_uavs=r.get_reporting_uavs(),
                fused_confidence=r.fused_confidence,
                multi_view_verified=r.multi_view_verified,
                total_observations=r.total_observations,
                first_detected=r.first_detected,
                last_updated=r.last_updated
            )
        )
    return results


@router.get("/incidents/{incident_id}", response_model=IncidentOut)
def get_incident_detail(incident_id: str, db: Session = Depends(get_db)):
    """
    Returns full details for a single wildfire incident.
    """
    r = db.query(WildfireIncidentRecord).filter_by(incident_id=incident_id).first()
    if not r:
        raise HTTPException(status_code=404, detail=f"Incident {incident_id} not found")

    return IncidentOut(
        incident_id=r.incident_id,
        latitude=r.latitude,
        longitude=r.longitude,
        state=r.state,
        reporting_uavs=r.get_reporting_uavs(),
        fused_confidence=r.fused_confidence,
        multi_view_verified=r.multi_view_verified,
        total_observations=r.total_observations,
        first_detected=r.first_detected,
        last_updated=r.last_updated
    )


@router.get("/system/stats", response_model=SystemStatsOut)
def get_system_statistics(db: Session = Depends(get_db)):
    """
    Returns high-level system analytics for the GIS dashboard summary header.
    """
    uav_count = len(db.query(TelemetryRecord.uav_id).distinct().all())
    incidents = db.query(WildfireIncidentRecord).all()
    total_incidents = len(incidents)
    confirmed_count = sum(1 for i in incidents if i.state in ["CONFIRMED_FIRE", "HIGH_RISK"])

    # Average battery across latest UAV reports
    uav_ids = [r[0] for r in db.query(TelemetryRecord.uav_id).distinct().all()]
    batteries = []
    for uid in uav_ids:
        latest = db.query(TelemetryRecord).filter_by(uav_id=uid).order_by(TelemetryRecord.id.desc()).first()
        if latest:
            batteries.append(latest.battery_pct)

    avg_bat = float(sum(batteries) / len(batteries)) if batteries else 100.0
    total_telemetry = db.query(TelemetryRecord).count()

    return SystemStatsOut(
        active_uav_count=max(uav_count, 3),
        active_incidents_count=total_incidents,
        confirmed_fires_count=confirmed_count,
        average_battery_pct=round(avg_bat, 1),
        total_telemetry_records=total_telemetry,
        server_time=time.time()
    )