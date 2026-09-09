"""
Pydantic Schemas for Request/Response Serialization and Type Validation
"""

from pydantic import BaseModel, Field
from typing import List, Optional, Dict, Any
from datetime import datetime


class TelemetryIn(BaseModel):
    uav_id: str
    timestamp: float
    lat: float
    lon: float
    alt_m: float
    heading: float
    speed_ms: float
    battery_pct: float
    mode: str


class TelemetryOut(BaseModel):
    uav_id: str
    timestamp: float
    latitude: float
    longitude: float
    altitude_m: float
    heading_deg: float
    speed_ms: float
    battery_pct: float
    mode: str

    class Config:
        from_attributes = True


class IncidentOut(BaseModel):
    incident_id: str
    latitude: float
    longitude: float
    state: str
    reporting_uavs: List[str]
    fused_confidence: float
    multi_view_verified: bool
    total_observations: int
    first_detected: float
    last_updated: float

    class Config:
        from_attributes = True


class CommandDispatchIn(BaseModel):
    target_uav_id: str
    action: str  # DISPATCH_INSPECT, RESUME_PATROL, RTL
    target_lat: Optional[float] = None
    target_lon: Optional[float] = None
    reason: Optional[str] = None


class CommandDispatchOut(BaseModel):
    command_id: int
    target_uav_id: str
    action: str
    status: str
    dispatched_at: datetime

    class Config:
        from_attributes = True


class SystemStatsOut(BaseModel):
    active_uav_count: int
    active_incidents_count: int
    confirmed_fires_count: int
    average_battery_pct: float
    total_telemetry_records: int
    server_time: float