"""
SQLAlchemy ORM Database Models
Defines tables for UAV flight telemetry, wildfire incidents, detections, and fleet commands.
"""

from sqlalchemy import Column, Integer, Float, String, Boolean, DateTime, Text
from datetime import datetime
import json
from backend.database import Base


class TelemetryRecord(Base):
    __tablename__ = "uav_telemetry"

    id = Column(Integer, primary_key=True, index=True, autoincrement=True)
    uav_id = Column(String(32), index=True, nullable=False)
    timestamp = Column(Float, nullable=False)
    latitude = Column(Float, nullable=False)
    longitude = Column(Float, nullable=False)
    altitude_m = Column(Float, nullable=False)
    heading_deg = Column(Float, nullable=False)
    speed_ms = Column(Float, nullable=False)
    battery_pct = Column(Float, nullable=False)
    mode = Column(String(32), nullable=False)
    created_at = Column(DateTime, default=datetime.utcnow)


class WildfireIncidentRecord(Base):
    __tablename__ = "wildfire_incidents"

    id = Column(Integer, primary_key=True, index=True, autoincrement=True)
    incident_id = Column(String(32), unique=True, index=True, nullable=False)
    latitude = Column(Float, nullable=False)
    longitude = Column(Float, nullable=False)
    state = Column(String(32), nullable=False)
    reporting_uavs = Column(Text, default="[]")  # JSON encoded list of UAV IDs
    fused_confidence = Column(Float, default=0.5)
    multi_view_verified = Column(Boolean, default=False)
    total_observations = Column(Integer, default=1)
    first_detected = Column(Float, nullable=False)
    last_updated = Column(Float, nullable=False)
    created_at = Column(DateTime, default=datetime.utcnow)

    def get_reporting_uavs(self) -> list:
        try:
            return json.loads(self.reporting_uavs)
        except Exception:
            return []

    def set_reporting_uavs(self, uav_list: list):
        self.reporting_uavs = json.dumps(list(set(uav_list)))


class DetectionEventRecord(Base):
    __tablename__ = "detection_events"

    id = Column(Integer, primary_key=True, index=True, autoincrement=True)
    uav_id = Column(String(32), index=True, nullable=False)
    state = Column(String(32), nullable=False)
    timestamp = Column(Float, nullable=False)
    tracked_count = Column(Integer, default=0)
    persistent_count = Column(Integer, default=0)
    plumes_json = Column(Text, default="[]")
    created_at = Column(DateTime, default=datetime.utcnow)


class FleetCommandRecord(Base):
    __tablename__ = "fleet_commands"

    id = Column(Integer, primary_key=True, index=True, autoincrement=True)
    target_uav_id = Column(String(32), index=True, nullable=False)
    action = Column(String(64), nullable=False)
    parameters_json = Column(Text, default="{}")
    status = Column(String(32), default="DISPATCHED")
    dispatched_at = Column(DateTime, default=datetime.utcnow)