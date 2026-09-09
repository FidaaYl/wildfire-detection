"""
UAV Flight Dynamics and Physics Simulation Engine
Implements 6-DOF kinematics, aerodynamic drag, wind disturbance, and LiPo battery discharge modeling.
"""

from dataclasses import dataclass, field
from typing import Tuple
import math
import numpy as np


@dataclass
class UAVState:
    """Represents the complete instantaneous physical state of the UAV."""
    # World frame position (Meters: x=East, y=North, z=Up)
    x: float = 0.0
    y: float = 0.0
    z: float = 100.0  # Altitude AGL

    # Global GPS Coordinates (WGS84)
    latitude: float = 37.7749
    longitude: float = -122.4194

    # Linear velocities (m/s)
    vx: float = 0.0
    vy: float = 0.0
    vz: float = 0.0

    # Euler angles (Degrees)
    roll_deg: float = 0.0
    pitch_deg: float = 0.0
    yaw_deg: float = 0.0  # Heading (0=North, 90=East)

    # Airspeed and Groundspeed (m/s)
    airspeed: float = 0.0
    groundspeed: float = 0.0

    # Battery System
    battery_percentage: float = 100.0
    battery_voltage: float = 25.2  # Fully charged 6S LiPo (4.2V/cell)
    current_draw_amps: float = 15.0

    # Gimbal State (Degrees)
    gimbal_pitch_deg: float = -45.0  # -90 = Nadir, 0 = Horizon
    gimbal_yaw_rel_deg: float = 0.0  # Relative to UAV heading


class UAVDynamics:
    """
    6-DOF UAV physics simulator with realistic flight envelope and battery kinematics.
    """

    METERS_PER_DEG_LAT = 111320.0
    GRAVITY = 9.80665

    def __init__(
        self,
        base_latitude: float = 37.7749,
        base_longitude: float = -122.4194,
        initial_altitude: float = 100.0,
        mass_kg: float = 3.5,
        max_speed_ms: float = 18.0,
        battery_capacity_mah: float = 6000.0
    ):
        self.base_lat = base_latitude
        self.base_lon = base_longitude
        self.mass_kg = mass_kg
        self.max_speed = max_speed_ms
        self.battery_capacity_mah = battery_capacity_mah
        self.battery_consumed_mah = 0.0

        # Physical constants
        self.drag_coeff = 0.35
        self.max_tilt_angle_deg = 30.0
        self.yaw_rate_max_deg_s = 45.0

        # Wind Vector (m/s)
        self.wind_speed_ms = 2.5
        self.wind_direction_deg = 45.0  # Blowing from North-East

        # State initialization
        self.state = UAVState(
            x=0.0,
            y=0.0,
            z=initial_altitude,
            latitude=base_latitude,
            longitude=base_longitude
        )

    def step(self, target_vx: float, target_vy: float, target_z: float, target_yaw_deg: float, dt: float = 0.1) -> UAVState:
        """
        Advances the simulation by dt seconds given control velocity and altitude setpoints.

        Args:
            target_vx: Desired East velocity (m/s).
            target_vy: Desired North velocity (m/s).
            target_z: Desired altitude AGL (m).
            target_yaw_deg: Desired heading angle (degrees).
            dt: Timestep (seconds).

        Returns:
            Updated UAVState instance.
        """
        # 1. Speed Limiting
        cmd_speed = math.hypot(target_vx, target_vy)
        if cmd_speed > self.max_speed:
            target_vx = (target_vx / cmd_speed) * self.max_speed
            target_vy = (target_vy / cmd_speed) * self.max_speed

        # 2. Acceleration / Inertia modeling (First-order lag)
        accel_limit = 4.0  # m/s^2 maximum acceleration
        dvx = np.clip(target_vx - self.state.vx, -accel_limit * dt, accel_limit * dt)
        dvy = np.clip(target_vy - self.state.vy, -accel_limit * dt, accel_limit * dt)
        self.state.vx += float(dvx)
        self.state.vy += float(dvy)

        # 3. Vertical Climb/Descent Controller
        climb_rate_max = 3.0  # m/s
        dz = target_z - self.state.z
        target_vz = np.clip(dz * 0.8, -climb_rate_max, climb_rate_max)
        self.state.vz += float(np.clip(target_vz - self.state.vz, -accel_limit * dt, accel_limit * dt))
        self.state.z += self.state.vz * dt
        self.state.z = max(0.0, self.state.z)

        # 4. Wind drift perturbation
        wind_rad = math.radians(self.wind_direction_deg)
        wind_vx = -self.wind_speed_ms * math.sin(wind_rad)
        wind_vy = -self.wind_speed_ms * math.cos(wind_rad)

        # 5. Position Integration (Ground velocity = Air velocity + Wind)
        ground_vx = self.state.vx + wind_vx * 0.15  # Partial wind drift under active stabilization
        ground_vy = self.state.vy + wind_vy * 0.15

        self.state.x += ground_vx * dt
        self.state.y += ground_vy * dt

        # 6. Global GPS Update
        delta_lat = self.state.y / self.METERS_PER_DEG_LAT
        meters_per_deg_lon = self.METERS_PER_DEG_LAT * math.cos(math.radians(self.base_lat))
        delta_lon = self.state.x / max(1e-6, meters_per_deg_lon)

        self.state.latitude = self.base_lat + delta_lat
        self.state.longitude = self.base_lon + delta_lon

        # 7. Attitude & Heading Integration
        self.state.groundspeed = float(math.hypot(ground_vx, ground_vy))
        self.state.airspeed = float(math.hypot(self.state.vx - wind_vx, self.state.vy - wind_vy))

        # Yaw turning rate limiter
        yaw_diff = (target_yaw_deg - self.state.yaw_deg + 180.0) % 360.0 - 180.0
        yaw_step = np.clip(yaw_diff, -self.yaw_rate_max_deg_s * dt, self.yaw_rate_max_deg_s * dt)
        self.state.yaw_deg = (self.state.yaw_deg + yaw_step) % 360.0

        # Roll and Pitch derived from horizontal accelerations
        self.state.pitch_deg = float(np.clip(-self.state.vy * 1.5, -self.max_tilt_angle_deg, self.max_tilt_angle_deg))
        self.state.roll_deg = float(np.clip(self.state.vx * 1.5, -self.max_tilt_angle_deg, self.max_tilt_angle_deg))

        # 8. LiPo Battery Discharge Model
        # Hover power ~ 14A, Cruise power ~ 18-25A
        base_hover_amps = 14.0
        speed_factor = (self.state.airspeed / self.max_speed) ** 1.5
        climb_factor = max(0.0, self.state.vz) * 2.0
        current_amps = base_hover_amps + 12.0 * speed_factor + climb_factor
        self.state.current_draw_amps = float(current_amps)

        mah_drawn = (current_amps * 1000.0) * (dt / 3600.0)
        self.battery_consumed_mah += mah_drawn
        rem_mah = max(0.0, self.battery_capacity_mah - self.battery_consumed_mah)
        self.state.battery_percentage = float(max(0.0, (rem_mah / self.battery_capacity_mah) * 100.0))

        # 6S LiPo voltage discharge curve (4.2V down to 3.3V per cell)
        cell_v = 3.3 + 0.9 * (self.state.battery_percentage / 100.0)
        self.state.battery_voltage = float(round(cell_v * 6.0, 2))

        return self.state