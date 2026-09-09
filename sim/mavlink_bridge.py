"""
MAVLink Telemetry Bridge
Encapsulates standard MAVLink message structures for UAV telemetry serialization and networking.
"""

from typing import Dict, Any
import time
import math
import numpy as np
from sim.uav_dynamics import UAVState


class MAVLinkBridge:
    """
    Encodes UAV kinematics into MAVLink-standard telemetry message structures.
    """

    MAV_TYPE_QUADROTOR = 2
    MAV_AUTOPILOT_PX4 = 12
    MAV_STATE_ACTIVE = 4

    def __init__(self, system_id: int = 1, component_id: int = 1):
        self.sys_id = system_id
        self.comp_id = component_id
        self.start_time = time.time()

    def generate_telemetry_packet(self, state: UAVState, mission_mode: str) -> Dict[str, Any]:
        """
        Constructs a complete telemetry packet containing standard MAVLink message equivalents.
        """
        now_ms = int((time.time() - self.start_time) * 1000)

        # 1. HEARTBEAT
        heartbeat = {
            "msg_type": "HEARTBEAT",
            "system_id": self.sys_id,
            "type": self.MAV_TYPE_QUADROTOR,
            "autopilot": self.MAV_AUTOPILOT_PX4,
            "system_status": self.MAV_STATE_ACTIVE,
            "custom_mode": mission_mode,
        }

        # 2. GLOBAL_POSITION_INT
        global_pos = {
            "msg_type": "GLOBAL_POSITION_INT",
            "time_boot_ms": now_ms,
            "lat": int(state.latitude * 1e7),
            "lon": int(state.longitude * 1e7),
            "alt": int(state.z * 1000),             # mm MSL / AGL
            "relative_alt": int(state.z * 1000),    # mm AGL
            "vx": int(state.vx * 100),              # cm/s
            "vy": int(state.vy * 100),
            "vz": int(state.vz * 100),
            "hdg": int(state.yaw_deg * 100),        # cdeg (0..35999)
        }

        # 3. ATTITUDE
        attitude = {
            "msg_type": "ATTITUDE",
            "time_boot_ms": now_ms,
            "roll": round(math.radians(state.roll_deg), 4),
            "pitch": round(math.radians(state.pitch_deg), 4),
            "yaw": round(math.radians(state.yaw_deg), 4),
            "rollspeed": 0.0,
            "pitchspeed": 0.0,
            "yawspeed": 0.0
        }

        # 4. VFR_HUD
        vfr_hud = {
            "msg_type": "VFR_HUD",
            "airspeed": round(state.airspeed, 2),
            "groundspeed": round(state.groundspeed, 2),
            "heading": int(round(state.yaw_deg)),
            "throttle": int(np.clip((state.airspeed / 18.0) * 100, 20, 100)),
            "alt": round(state.z, 2),
            "climb": round(state.vz, 2)
        }

        # 5. SYS_STATUS (Battery)
        sys_status = {
            "msg_type": "SYS_STATUS",
            "voltage_battery": int(state.battery_voltage * 1000),  # mV
            "current_battery": int(state.current_draw_amps * 100),  # cA
            "battery_remaining": int(round(state.battery_percentage))
        }

        # 6. MOUNT_ORIENTATION (Gimbal)
        gimbal_status = {
            "msg_type": "MOUNT_ORIENTATION",
            "pitch": round(state.gimbal_pitch_deg, 2),
            "roll": 0.0,
            "yaw_absolute": round((state.yaw_deg + state.gimbal_yaw_rel_deg) % 360.0, 2)
        }

        return {
            "timestamp_ms": now_ms,
            "uav_id": f"UAV-{self.sys_id:02d}",
            "heartbeat": heartbeat,
            "global_position": global_pos,
            "attitude": attitude,
            "vfr_hud": vfr_hud,
            "sys_status": sys_status,
            "gimbal": gimbal_status,
            "human_readable": {
                "latitude": state.latitude,
                "longitude": state.longitude,
                "altitude_m": state.z,
                "heading_deg": state.yaw_deg,
                "battery_pct": state.battery_percentage,
                "mode": mission_mode
            }
        }