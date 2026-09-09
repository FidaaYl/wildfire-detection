"""
WebSocket Connection & Broadcast Manager
Broadcasts 5Hz live fleet telemetry and instant wildfire alerts to connected web dashboards.
"""

from fastapi import WebSocket
from typing import List, Set, Any
import json
import asyncio
import time


class WebSocketManager:
    def __init__(self):
        self.active_connections: Set[WebSocket] = set()
        self.lock = asyncio.Lock()

    async def connect(self, websocket: WebSocket):
        await websocket.accept()
        async with self.lock:
            self.active_connections.add(websocket)

    async def disconnect(self, websocket: WebSocket):
        async with self.lock:
            self.active_connections.discard(websocket)

    async def broadcast(self, event_type: str, data: Any):
        """Broadcasts a structured JSON payload to all active WebSocket clients."""
        payload = {
            "type": event_type,
            "timestamp": time.time(),
            "data": data
        }
        text_data = json.dumps(payload)

        # Snapshot active connections under lock
        async with self.lock:
            clients = list(self.active_connections)

        for client in clients:
            try:
                await client.send_text(text_data)
            except Exception:
                await self.disconnect(client)


ws_manager = WebSocketManager()