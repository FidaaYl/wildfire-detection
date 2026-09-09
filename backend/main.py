"""
FastAPI Central Backend Platform & WebSocket Server
Main entry point for REST API endpoints, real-time GIS stream broadcasting, and static dashboard serving.
"""

from fastapi import FastAPI, WebSocket, WebSocketDisconnect
from fastapi.middleware.cors import CORSMiddleware
from fastapi.staticfiles import StaticFiles
from contextlib import asynccontextmanager
import asyncio
import os

from backend.database import engine, Base
from backend.models import *
from backend.ws_manager import ws_manager
from backend.mqtt_ingestor import MQTTIngestionService
from backend.routes import fleet, incidents, media, benchmark, simulation
from net.mqtt_client import MQTTBrokerRouter

# Global Shared MQTT Broker for whole system
mqtt_broker = MQTTBrokerRouter()
mqtt_ingestor = MQTTIngestionService(broker=mqtt_broker)


@asynccontextmanager
async def lifespan(app: FastAPI):
    # 1. Initialize SQLite Database Schema
    Base.metadata.create_all(bind=engine)
    
    # 2. Attach running event loop to MQTT Ingestion Bridge
    loop = asyncio.get_running_loop()
    mqtt_ingestor.set_event_loop(loop)
    print("FastAPI Wildfire Backend Initialized with SQLite ORM, MQTT Bridge, and Media Studio.")
    yield


app = FastAPI(
    title="Intelligent Wildfire Multi-UAV Response Platform",
    description="Central Backend API for UAV Fleet Management, Wildfire Incidents, and Real-Time GIS Telemetry",
    version="1.0.0",
    lifespan=lifespan
)

# Enable CORS for Next.js / React Frontend Dashboard
app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],
    allow_credentials=True,
    allow_methods=["*"],
    allow_headers=["*"],
)

# Register REST Routers
app.include_router(fleet.router)
app.include_router(incidents.router)
app.include_router(media.router)
app.include_router(benchmark.router)
app.include_router(simulation.router)


@app.get("/api/health")
def health_check():
    return {
        "system": "Intelligent Early Wildfire Detection & Multi-UAV Response Platform",
        "status": "ONLINE",
        "version": "1.0.0",
        "ws_stream": "/ws/fleet"
    }


@app.websocket("/ws/fleet")
async def websocket_fleet_stream(websocket: WebSocket):
    """
    Real-Time WebSocket Stream for connected GCS and Web Dashboards.
    Broadcasts 5Hz UAV telemetry, detection events, and critical alerts.
    """
    await ws_manager.connect(websocket)
    try:
        while True:
            data = await websocket.receive_text()
    except WebSocketDisconnect:
        await ws_manager.disconnect(websocket)
    except Exception:
        await ws_manager.disconnect(websocket)


# Mount Static Dashboard at Root
dashboard_dir = "D:/wildfire-detection/dashboard"
if os.path.exists(dashboard_dir):
    app.mount("/", StaticFiles(directory=dashboard_dir, html=True), name="dashboard")


if __name__ == "__main__":
    import uvicorn
    uvicorn.run("backend.main:app", host="127.0.0.1", port=8000, reload=False)