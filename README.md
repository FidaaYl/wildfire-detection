# Wildfire AI - Spatial-Temporal Detection & UAV Swarm System

An intelligent autonomous wildfire detection, spatial-temporal analysis, and multi-UAV swarm surveillance platform powered by YOLO11, SAHI sliced inference, and real-time MAVLink telemetry.

---

## Key Features

- **Custom YOLO11 Master Model**: Fine-tuned for small smoke plume and early-stage wildfire detection with hard negative mining.
- **Spatial-Temporal Engine**:
  - **SAHI Sliced Inference**: High-resolution image slicing for distant plume detection.
  - **Persistence Filtering**: Suppresses transient false alarms across sequential frames.
  - **Plume Tracker**: Trajectory and expansion estimation.
  - **GPS Geolocation**: Computes target geographic coordinates from UAV telemetry and camera geometry.
- **Autonomous UAV Simulation & Swarm Orchestration**:
  - Realistic 6-DOF flight dynamics with wind disturbances.
  - MAVLink telemetry bridge.
  - Multi-UAV swarm fleet coordination and mission assignment.
- **Real-Time Streaming & Control**:
  - FastAPI backend with WebSocket live streams and telemetry ingestion.
  - Interactive mission dashboard for map-based fleet monitoring and alert triage.
- **Networked Fleet Architecture**:
  - MQTT and WebSocket communications with store-and-forward resilience for intermittent connectivity.

---

## Directory Structure

```
wildfire-detection/
├── backend/            # FastAPI REST & WebSocket server
├── config/             # Training and dataset configuration
├── dashboard/          # Mission control frontend UI
├── evaluation/         # Model evaluation & metrics calculation
├── inference/          # Video & single-frame inference pipelines
├── models/             # Pretrained weights (YOLO11n, custom models)
├── net/                # Networking (MQTT, WebSocket gateway, store-and-forward)
├── notebooks/          # Exploratory research notebooks
├── results/            # Benchmark metrics, plots, and demo assets
├── scripts/            # Dataset ingestion, negative mining & training workflows
├── sim/                # UAV simulation, camera models & MAVLink bridge
├── swarm/              # Fleet orchestration & multi-agent mission dispatch
├── temporal/           # SAHI engine, persistence filter & plume tracking
└── training/           # Model training and fine-tuning routines
```

---

## Quickstart

### 1. Environment Setup

```bash
python -m venv .venv
.venv\Scripts\activate
pip install -r requirements.txt
```

### 2. Dataset Setup

Download and prepare the wildfire dataset:

```bash
python scripts/01_download_dataset.py
python scripts/06_assemble_dataset.py
```

### 3. Launch Dashboard & Detection Server

```bash
.\Start_Wildfire_Dashboard.bat
```

Or start manually via uvicorn:

```bash
uvicorn backend.main:app --host 127.0.0.1 --port 8000
```

Navigate to `http://127.0.0.1:8000/` in your browser.

---

## License

Private repository. All rights reserved.
