"""
WebSocket Real-Time Stream Gateway
Broadcasts live UAV fleet telemetry and wildfire alerts to connected web dashboards.
"""

from typing import Set, Dict, Any, Callable
import json
import time
import threading
from net.mqtt_client import MQTTBrokerRouter, MQTTMessage


class WebSocketGateway:
    """
    Simulated high-throughput WebSocket broadcast gateway for real-time frontend monitoring.
    """

    def __init__(self, broker: MQTTBrokerRouter):
        self.broker = broker
        self.active_listeners: Set[Callable[[dict], None]] = set()
        self._lock = threading.Lock()

        # Subscribe to all UAV telemetry and detections via wildcard
        self.broker.subscribe("uav/+/telemetry", self._on_telemetry_stream)
        self.broker.subscribe("uav/+/detections", self._on_detection_stream)
        self.broker.subscribe("uav/+/alerts", self._on_alert_stream)

    def register_client(self, client_callback: Callable[[dict], None]):
        """Registers a connected web client stream listener."""
        with self._lock:
            self.active_listeners.add(client_callback)

    def unregister_client(self, client_callback: Callable[[dict], None]):
        """Unregisters a web client stream listener."""
        with self._lock:
            self.active_listeners.discard(client_callback)

    def _broadcast(self, event_type: str, data: Any):
        payload = {
            "type": event_type,
            "timestamp": time.time(),
            "data": data
        }
        with self._lock:
            for listener in self.active_listeners:
                try:
                    listener(payload)
                except Exception as e:
                    print(f"[WS ERROR] Broadcast failed: {e}")

    def _on_telemetry_stream(self, msg: MQTTMessage):
        data = json.loads(msg.payload) if isinstance(msg.payload, str) else msg.payload
        self._broadcast("TELEMETRY_UPDATE", data)

    def _on_detection_stream(self, msg: MQTTMessage):
        data = json.loads(msg.payload) if isinstance(msg.payload, str) else msg.payload
        self._broadcast("DETECTION_EVENT", data)

    def _on_alert_stream(self, msg: MQTTMessage):
        data = json.loads(msg.payload) if isinstance(msg.payload, str) else msg.payload
        self._broadcast("CRITICAL_ALERT", data)