"""
Tactical RF / 4G-LTE Network Channel Simulator
Simulates real-world aerial telemetry link impairments: latency jitter, packet drops, and signal blackouts.
"""

from typing import Optional, Callable, List, Tuple
import random
import time
import threading
import queue
from net.mqtt_client import MQTTMessage


class NetworkChannelSimulator:
    """
    Impairment proxy for wireless data links between UAV fleet and Ground Control Station.
    """

    def __init__(
        self,
        mean_latency_ms: float = 80.0,
        latency_jitter_ms: float = 25.0,
        packet_loss_rate: float = 0.05,
        blackout_active: bool = False
    ):
        """
        Args:
            mean_latency_ms: Average transmission delay (ms).
            latency_jitter_ms: Standard deviation of latency (ms).
            packet_loss_rate: Probability of packet drop (0.0 to 1.0).
            blackout_active: If True, all packets are dropped (100% loss).
        """
        self.mean_latency_ms = mean_latency_ms
        self.latency_jitter_ms = latency_jitter_ms
        self.packet_loss_rate = packet_loss_rate
        self.blackout_active = blackout_active

        # Statistics
        self.total_sent = 0
        self.total_delivered = 0
        self.total_dropped = 0

    def transmit(self, message: MQTTMessage, on_deliver: Callable[[MQTTMessage], None]):
        """
        Transmits a message through the simulated RF channel with latency and drop probability.
        """
        self.total_sent += 1

        # 1. Evaluate Packet Loss / Blackout
        if self.blackout_active or random.random() < self.packet_loss_rate:
            self.total_dropped += 1
            return  # Dropped in transit

        # 2. Compute Latency with Gaussian Jitter
        latency_ms = max(5.0, random.gauss(self.mean_latency_ms, self.latency_jitter_ms))
        latency_sec = latency_ms / 1000.0

        # 3. Schedule delivery after latency
        def _deliver():
            time.sleep(latency_sec)
            self.total_delivered += 1
            on_deliver(message)

        thread = threading.Thread(target=_deliver, daemon=True)
        thread.start()

    def set_blackout(self, active: bool):
        """Toggles complete communication blackout (e.g. UAV flying behind mountain ridge)."""
        self.blackout_active = active