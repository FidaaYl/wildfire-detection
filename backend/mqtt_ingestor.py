"""
MQTT Background Ingestion Worker
Subscribes to MQTT topics, persists telemetry & incidents in SQLite, and forwards to WebSocket clients.
"""

from typing import Optional
import json
import asyncio
import threading

from net.mqtt_client import MQTTBrokerRouter, MQTTMessage
from backend.database import SessionLocal
from backend.models import TelemetryRecord, WildfireIncidentRecord, DetectionEventRecord
from backend.ws_manager import ws_manager
from swarm.target_correlator import MultiUAVTargetCorrelator


class MQTTIngestionService:
    def __init__(self, broker: MQTTBrokerRouter, loop: Optional[asyncio.AbstractEventLoop] = None):
        self.broker = broker
        self.loop = loop
        self.correlator = MultiUAVTargetCorrelator(cluster_radius_m=60.0)

        # Wire MQTT subscriptions
        self.broker.subscribe("uav/+/telemetry", self._on_telemetry)
        self.broker.subscribe("uav/+/detections", self._on_detection)
        self.broker.subscribe("uav/+/alerts", self._on_alert)

    def set_event_loop(self, loop: asyncio.AbstractEventLoop):
        self.loop = loop

    def _on_telemetry(self, msg: MQTTMessage):
        data = json.loads(msg.payload) if isinstance(msg.payload, str) else msg.payload
        
        # 1. Save to Database
        db = SessionLocal()
        try:
            record = TelemetryRecord(
                uav_id=data["uav_id"],
                timestamp=data["timestamp"],
                latitude=data["lat"],
                longitude=data["lon"],
                altitude_m=data["alt_m"],
                heading_deg=data["heading"],
                speed_ms=data["speed_ms"],
                battery_pct=data["battery_pct"],
                mode=data["mode"]
            )
            db.add(record)
            db.commit()
        except Exception as e:
            db.rollback()
        finally:
            db.close()

        # 2. Forward to WebSocket Clients asynchronously
        if self.loop and self.loop.is_running():
            asyncio.run_coroutine_threadsafe(
                ws_manager.broadcast("TELEMETRY_UPDATE", data),
                self.loop
            )

    def _on_detection(self, msg: MQTTMessage):
        data = json.loads(msg.payload) if isinstance(msg.payload, str) else msg.payload
        uav_id = data.get("uav_id", "UNKNOWN")
        state = data.get("state", "NORMAL")
        timestamp = data.get("timestamp", 0.0)

        # Correlate GPS coordinates
        db = SessionLocal()
        try:
            for plume in data.get("plumes", []):
                target_lat = plume.get("target_lat")
                target_lon = plume.get("target_lon")
                conf = plume.get("ema_confidence", 0.5)

                if target_lat and target_lon:
                    incident, is_new = self.correlator.ingest_detection(
                        uav_id=uav_id, target_lat=target_lat, target_lon=target_lon,
                        confidence=conf, state=state, timestamp=timestamp
                    )

                    # Update database incident record
                    db_inc = db.query(WildfireIncidentRecord).filter_by(incident_id=incident.incident_id).first()
                    if not db_inc:
                        db_inc = WildfireIncidentRecord(
                            incident_id=incident.incident_id,
                            latitude=incident.latitude,
                            longitude=incident.longitude,
                            state=incident.state,
                            reporting_uavs=json.dumps(list(incident.reporting_uavs)),
                            fused_confidence=incident.fused_confidence,
                            multi_view_verified=incident.multi_view_verified,
                            total_observations=incident.total_observation_count,
                            first_detected=incident.first_detected_time,
                            last_updated=incident.last_updated_time
                        )
                        db.add(db_inc)
                    else:
                        db_inc.latitude = incident.latitude
                        db_inc.longitude = incident.longitude
                        db_inc.state = incident.state
                        db_inc.reporting_uavs = json.dumps(list(incident.reporting_uavs))
                        db_inc.fused_confidence = incident.fused_confidence
                        db_inc.multi_view_verified = incident.multi_view_verified
                        db_inc.total_observations = incident.total_observation_count
                        db_inc.last_updated = incident.last_updated_time
                    
                    db.commit()

                    # Broadcast to WebSocket
                    inc_dict = {
                        "incident_id": incident.incident_id,
                        "latitude": incident.latitude,
                        "longitude": incident.longitude,
                        "state": incident.state,
                        "reporting_uavs": list(incident.reporting_uavs),
                        "fused_confidence": incident.fused_confidence,
                        "multi_view_verified": incident.multi_view_verified
                    }
                    if self.loop and self.loop.is_running():
                        asyncio.run_coroutine_threadsafe(
                            ws_manager.broadcast("INCIDENT_UPDATE", inc_dict),
                            self.loop
                        )
        except Exception as e:
            db.rollback()
        finally:
            db.close()

    def _on_alert(self, msg: MQTTMessage):
        data = json.loads(msg.payload) if isinstance(msg.payload, str) else msg.payload
        if self.loop and self.loop.is_running():
            asyncio.run_coroutine_threadsafe(
                ws_manager.broadcast("CRITICAL_ALERT", data),
                self.loop
            )