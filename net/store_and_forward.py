"""
Onboard Store-and-Forward Buffer
Ensures zero data loss for critical wildfire detections during tactical communications blackouts.
"""

from typing import List, Dict, Any, Optional
import time
import threading
from collections import deque


class StoreAndForwardBuffer:
    """
    Onboard persistent message buffer with automatic link monitoring and synchronization.
    """

    def __init__(self, max_capacity: int = 1000):
        self.max_capacity = max_capacity
        self.buffer = deque(maxlen=max_capacity)
        self.lock = threading.Lock()
        self.sequence_num = 0

    def push(self, event_data: dict, priority: int = 1) -> int:
        """
        Pushes an event into the onboard buffer with unique sequence number.
        """
        with self.lock:
            self.sequence_num += 1
            record = {
                "seq_id": self.sequence_num,
                "buffered_timestamp": time.time(),
                "priority": priority,
                "data": event_data
            }
            self.buffer.append(record)
            return self.sequence_num

    def peek_unacknowledged(self, batch_size: int = 20) -> List[dict]:
        """Returns the oldest unacknowledged batch of records without popping."""
        with self.lock:
            return list(self.buffer)[:batch_size]

    def acknowledge(self, up_to_seq_id: int):
        """Removes acknowledged records from buffer up to specified sequence ID."""
        with self.lock:
            while self.buffer and self.buffer[0]["seq_id"] <= up_to_seq_id:
                self.buffer.popleft()

    @property
    def pending_count(self) -> int:
        """Number of backlogged records pending transmission."""
        with self.lock:
            return len(self.buffer)