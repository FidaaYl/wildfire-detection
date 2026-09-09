"""
MQTT Telemetry & Event Publisher / Broker
Implements distributed pub/sub messaging for UAV fleet telemetry and wildfire detection events.
"""

from typing import Dict, List, Callable, Any, Optional
import json
import time
import queue
import threading


class MQTTMessage:
    """Represents a discrete MQTT packet with topic, payload, QoS, and timestamp."""
    def __init__(self, topic: str, payload: Any, qos: int = 0, retain: bool = False):
        self.topic = topic
        self.payload = payload if isinstance(payload, str) else json.dumps(payload)
        self.qos = qos
        self.retain = retain
        self.timestamp = time.time()

    def to_dict(self) -> dict:
        return {
            "topic": self.topic,
            "payload": json.loads(self.payload) if isinstance(self.payload, str) else self.payload,
            "qos": self.qos,
            "retain": self.retain,
            "timestamp": self.timestamp
        }


class MQTTBrokerRouter:
    """
    High-performance in-memory MQTT message router and dispatcher.
    Supports wildcard subscriptions ('#', '+'), QoS routing, and topic filtering.
    """

    def __init__(self):
        self._subscribers: Dict[str, List[Callable[[MQTTMessage], None]]] = {}
        self._retained_messages: Dict[str, MQTTMessage] = {}
        self._lock = threading.RLock()

    def subscribe(self, topic_filter: str, callback: Callable[[MQTTMessage], None]):
        """Subscribes a callback to a topic or wildcard pattern."""
        with self._lock:
            if topic_filter not in self._subscribers:
                self._subscribers[topic_filter] = []
            self._subscribers[topic_filter].append(callback)

            # Deliver retained message if exists
            if topic_filter in self._retained_messages:
                callback(self._retained_messages[topic_filter])

    def publish(self, message: MQTTMessage):
        """Publishes a message to all matching subscribers."""
        with self._lock:
            if message.retain:
                self._retained_messages[message.topic] = message

            # Snapshot matching callbacks to prevent nested lock issues
            matching_callbacks = []
            for topic_filter, callbacks in self._subscribers.items():
                if self._topic_matches(topic_filter, message.topic):
                    matching_callbacks.extend(callbacks)

        # Dispatch outside lock
        for cb in matching_callbacks:
            try:
                cb(message)
            except Exception as e:
                print(f"[MQTT ERROR] Subscriber callback failed: {e}")

    @staticmethod
    def _topic_matches(pattern: str, topic: str) -> bool:
        """Matches MQTT topics with wildcards '+' (single level) and '#' (multi-level)."""
        if pattern == "#" or pattern == topic:
            return True
        p_parts = pattern.split("/")
        t_parts = topic.split("/")
        
        for i, p in enumerate(p_parts):
            if p == "#":
                return True
            if i >= len(t_parts):
                return False
            if p != "+" and p != t_parts[i]:
                return False
        return len(p_parts) == len(t_parts)


class UAVMQTTClient:
    """
    Onboard UAV MQTT publisher client.
    Streams telemetry, detection events, and subscribes to GCS commands.
    """

    def __init__(self, uav_id: str, broker: Optional[MQTTBrokerRouter] = None):
        self.uav_id = uav_id
        self.broker = broker or MQTTBrokerRouter()
        self.command_callback: Optional[Callable[[dict], None]] = None

        # Subscribe to command channel
        self.cmd_topic = f"uav/{self.uav_id}/command"
        self.broker.subscribe(self.cmd_topic, self._on_command_received)

    def _on_command_received(self, msg: MQTTMessage):
        if self.command_callback:
            try:
                data = json.loads(msg.payload) if isinstance(msg.payload, str) else msg.payload
                self.command_callback(data)
            except Exception as e:
                print(f"[{self.uav_id}] Command parsing error: {e}")

    def publish_telemetry(self, telemetry_data: dict, qos: int = 0):
        """Publishes high-rate telemetry to uav/{uav_id}/telemetry."""
        topic = f"uav/{self.uav_id}/telemetry"
        msg = MQTTMessage(topic=topic, payload=telemetry_data, qos=qos)
        self.broker.publish(msg)

    def publish_detection(self, detection_event: dict, qos: int = 1):
        """Publishes structured wildfire detection to uav/{uav_id}/detections."""
        topic = f"uav/{self.uav_id}/detections"
        msg = MQTTMessage(topic=topic, payload=detection_event, qos=qos)
        self.broker.publish(msg)

    def publish_alert(self, alert_data: dict, qos: int = 2):
        """Publishes high-priority emergency alert to uav/{uav_id}/alerts."""
        topic = f"uav/{self.uav_id}/alerts"
        msg = MQTTMessage(topic=topic, payload=alert_data, qos=qos, retain=True)
        self.broker.publish(msg)