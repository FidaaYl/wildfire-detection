"""
Autonomous Mission Controller and Search Pattern Planner
Generates Boustrophedon (lawn-mower) coverage paths, executes waypoint guidance,
and implements threat reaction maneuvers (inspection & orbit).
"""

from enum import Enum
from typing import List, Tuple, Optional
import math
import numpy as np

from sim.uav_dynamics import UAVState


class MissionMode(str, Enum):
    TAKEOFF = "TAKEOFF"
    PATROL_GRID = "PATROL_GRID"
    STANDBY = "STANDBY"
    INSPECTING = "INSPECTING"
    ORBITING = "ORBITING"
    RETURN_TO_LAUNCH = "RETURN_TO_LAUNCH"
    LANDED = "LANDED"


class MissionController:
    """
    Autonomous flight controller managing search grids, trajectory tracking,
    and adaptive mission rerouting upon wildfire detection.
    """

    METERS_PER_DEG_LAT = 111320.0

    def __init__(
        self,
        home_lat: float = 37.7749,
        home_lon: float = -122.4194,
        patrol_altitude: float = 100.0,
        cruising_speed_ms: float = 12.0
    ):
        self.home_lat = home_lat
        self.home_lon = home_lon
        self.patrol_alt = patrol_altitude
        self.cruise_speed = cruising_speed_ms

        self.mode: MissionMode = MissionMode.PATROL_GRID
        self.waypoints: List[Tuple[float, float, float]] = []  # [(x_m, y_m, z_m)]
        self.current_wp_index: int = 0
        self.acceptance_radius_m: float = 6.0

        # Threat Inspection State
        self.threat_target_xy: Optional[Tuple[float, float]] = None
        self.threat_target_gps: Optional[Tuple[float, float]] = None
        self.orbit_angle_rad: float = 0.0
        self.orbit_radius_m: float = 40.0
        self.orbit_speed_ms: float = 6.0
        self.inspection_altitude: float = 60.0

    def generate_search_grid(
        self,
        area_width_m: float = 1000.0,
        area_height_m: float = 1000.0,
        lane_spacing_m: float = 80.0
    ) -> List[Tuple[float, float, float]]:
        """
        Generates optimal Boustrophedon (lawn-mower) grid waypoints covering target forest area.
        """
        wps = []
        num_lanes = int(math.ceil(area_width_m / lane_spacing_m))

        for lane in range(num_lanes):
            x = lane * lane_spacing_m
            if lane % 2 == 0:
                # Sweep South to North
                wps.append((x, 0.0, self.patrol_alt))
                wps.append((x, area_height_m, self.patrol_alt))
            else:
                # Sweep North to South
                wps.append((x, area_height_m, self.patrol_alt))
                wps.append((x, 0.0, self.patrol_alt))

        self.waypoints = wps
        self.current_wp_index = 0
        self.mode = MissionMode.PATROL_GRID
        return self.waypoints

    def trigger_threat_inspection(self, target_lat: float, target_lon: float):
        """
        Interrupts patrol grid / standby and reroutes UAV to investigate a detected wildfire coordinate.
        """
        delta_lat = target_lat - self.home_lat
        delta_lon = target_lon - self.home_lon

        target_y = delta_lat * self.METERS_PER_DEG_LAT
        meters_per_deg_lon = self.METERS_PER_DEG_LAT * math.cos(math.radians(self.home_lat))
        target_x = delta_lon * meters_per_deg_lon

        self.threat_target_xy = (target_x, target_y)
        self.threat_target_gps = (target_lat, target_lon)
        self.mode = MissionMode.INSPECTING
        self.orbit_angle_rad = 0.0

    def resume_patrol_grid(self):
        """Resumes regular search grid patrol."""
        self.threat_target_xy = None
        self.threat_target_gps = None
        self.mode = MissionMode.PATROL_GRID

    def update(self, uav_state: UAVState, dt: float = 0.1) -> Tuple[float, float, float, float, float]:
        """
        Calculates guidance velocity setpoints and gimbal orientation.
        """
        # Low Battery Failsafe
        if uav_state.battery_percentage <= 15.0 and self.mode != MissionMode.RETURN_TO_LAUNCH:
            self.mode = MissionMode.RETURN_TO_LAUNCH

        if self.mode == MissionMode.STANDBY:
            # Loiter / Station keep at current position
            return 0.0, 0.0, self.patrol_alt, uav_state.yaw_deg, -45.0

        elif self.mode == MissionMode.PATROL_GRID:
            if not self.waypoints or self.current_wp_index >= len(self.waypoints):
                self.mode = MissionMode.RETURN_TO_LAUNCH
                return 0.0, 0.0, self.patrol_alt, uav_state.yaw_deg, -45.0

            target_wp = self.waypoints[self.current_wp_index]
            dx = target_wp[0] - uav_state.x
            dy = target_wp[1] - uav_state.y
            dist = math.hypot(dx, dy)

            # Waypoint reached
            if dist < self.acceptance_radius_m:
                self.current_wp_index += 1
                if self.current_wp_index >= len(self.waypoints):
                    self.mode = MissionMode.RETURN_TO_LAUNCH
                    return 0.0, 0.0, self.patrol_alt, uav_state.yaw_deg, -45.0
                target_wp = self.waypoints[self.current_wp_index]
                dx = target_wp[0] - uav_state.x
                dy = target_wp[1] - uav_state.y
                dist = math.hypot(dx, dy)

            desired_heading_deg = (math.degrees(math.atan2(dx, dy)) + 360.0) % 360.0
            vx = (dx / max(1e-3, dist)) * self.cruise_speed
            vy = (dy / max(1e-3, dist)) * self.cruise_speed
            return vx, vy, self.patrol_alt, desired_heading_deg, -45.0

        elif self.mode == MissionMode.INSPECTING:
            if not self.threat_target_xy:
                self.mode = MissionMode.PATROL_GRID
                return 0.0, 0.0, self.patrol_alt, uav_state.yaw_deg, -45.0

            dx = self.threat_target_xy[0] - uav_state.x
            dy = self.threat_target_xy[1] - uav_state.y
            dist = math.hypot(dx, dy)

            if dist <= self.orbit_radius_m * 1.5:
                # Transition to orbit maneuver
                self.mode = MissionMode.ORBITING
                self.orbit_angle_rad = math.atan2(uav_state.y - self.threat_target_xy[1], uav_state.x - self.threat_target_xy[0])

            desired_heading_deg = (math.degrees(math.atan2(dx, dy)) + 360.0) % 360.0
            vx = (dx / max(1e-3, dist)) * self.cruise_speed
            vy = (dy / max(1e-3, dist)) * self.cruise_speed
            
            # Dynamically pitch gimbal at target
            pitch_angle = -math.degrees(math.atan2(uav_state.z, max(10.0, dist)))
            return vx, vy, self.inspection_altitude, desired_heading_deg, float(np.clip(pitch_angle, -85.0, -20.0))

        elif self.mode == MissionMode.ORBITING:
            if not self.threat_target_xy:
                self.mode = MissionMode.PATROL_GRID
                return 0.0, 0.0, self.patrol_alt, uav_state.yaw_deg, -45.0

            # Advance orbit angle: omega = v / r
            angular_velocity = self.orbit_speed_ms / self.orbit_radius_m
            self.orbit_angle_rad = (self.orbit_angle_rad + angular_velocity * dt) % (2.0 * math.pi)

            # Desired position on circle
            orbit_x = self.threat_target_xy[0] + self.orbit_radius_m * math.cos(self.orbit_angle_rad)
            orbit_y = self.threat_target_xy[1] + self.orbit_radius_m * math.sin(self.orbit_angle_rad)

            dx = orbit_x - uav_state.x
            dy = orbit_y - uav_state.y
            dist = math.hypot(dx, dy)

            vx = (dx / max(1e-3, dist)) * self.orbit_speed_ms
            vy = (dy / max(1e-3, dist)) * self.orbit_speed_ms

            # Point camera and heading directly at center of wildfire
            fire_dx = self.threat_target_xy[0] - uav_state.x
            fire_dy = self.threat_target_xy[1] - uav_state.y
            heading_to_fire = (math.degrees(math.atan2(fire_dx, fire_dy)) + 360.0) % 360.0
            pitch_to_fire = -math.degrees(math.atan2(uav_state.z, max(5.0, math.hypot(fire_dx, fire_dy))))

            return vx, vy, self.inspection_altitude, heading_to_fire, float(np.clip(pitch_to_fire, -85.0, -25.0))

        elif self.mode == MissionMode.RETURN_TO_LAUNCH:
            dx = 0.0 - uav_state.x
            dy = 0.0 - uav_state.y
            dist = math.hypot(dx, dy)

            if dist < self.acceptance_radius_m:
                if uav_state.z <= 2.0:
                    self.mode = MissionMode.LANDED
                    return 0.0, 0.0, 0.0, uav_state.yaw_deg, -90.0
                return 0.0, 0.0, 0.0, uav_state.yaw_deg, -90.0

            desired_heading_deg = (math.degrees(math.atan2(dx, dy)) + 360.0) % 360.0
            vx = (dx / max(1e-3, dist)) * self.cruise_speed
            vy = (dy / max(1e-3, dist)) * self.cruise_speed
            return vx, vy, self.patrol_alt, desired_heading_deg, -45.0

        return 0.0, 0.0, self.patrol_alt, uav_state.yaw_deg, -45.0