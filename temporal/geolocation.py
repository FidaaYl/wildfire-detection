"""
UAV Target Geolocation & Positional Uncertainty Engine
Calculates estimated 3D ground target coordinates (Lat, Lon) and positional uncertainty (CEP-95 radius in meters)
from UAV GPS, Altitude (AGL), Heading, Gimbal Angles, and Camera Field-of-View (FOV).
"""

from dataclasses import dataclass
from typing import Tuple, Optional, Dict, Any
import numpy as np


@dataclass
class UAVTelemetry:
    latitude: float          # deg (WGS84)
    longitude: float         # deg (WGS84)
    altitude_agl: float      # meters above ground level
    heading_deg: float       # 0-360 deg true north
    gimbal_pitch_deg: float  # negative looking down (e.g. -45 deg)
    gimbal_yaw_rel_deg: float = 0.0 # relative to UAV heading
    roll_deg: float = 0.0    # UAV roll
    pitch_deg: float = 0.0   # UAV pitch
    hfov_deg: float = 60.0   # Horizontal FOV
    vfov_deg: float = 45.0   # Vertical FOV


class GeolocationEstimator:
    def __init__(self, earth_radius_m: float = 6378137.0):
        self.R = earth_radius_m

    def estimate_target_coordinates(
        self,
        telemetry: UAVTelemetry,
        centroid_normalized: Tuple[float, float]
    ) -> Optional[Tuple[float, float, float, float, Dict[str, Any]]]:
        """
        Projects an optical detection centroid [cx_norm, cy_norm] in [0, 1] to WGS84 ground coordinates.
        Returns: (target_lat, target_lon, ground_distance_m, uncertainty_radius_m, meta_dict)
        """
        cx, cy = centroid_normalized
        alt = max(5.0, telemetry.altitude_agl)
        
        # Pixel offsets from optical center (-0.5 to +0.5)
        dx_norm = cx - 0.5
        dy_norm = cy - 0.5

        # Angular offsets in camera frame
        hfov_rad = np.radians(telemetry.hfov_deg)
        vfov_rad = np.radians(telemetry.vfov_deg)
        
        yaw_offset_rad = dx_norm * hfov_rad
        pitch_offset_rad = -dy_norm * vfov_rad # Y points down in image

        # Total line-of-sight elevation angle (gimbal pitch + pixel elevation)
        gimbal_pitch_rad = np.radians(telemetry.gimbal_pitch_deg)
        total_pitch_rad = gimbal_pitch_rad + pitch_offset_rad

        # Total line-of-sight azimuth angle (UAV heading + gimbal yaw + pixel yaw)
        heading_rad = np.radians(telemetry.heading_deg)
        gimbal_yaw_rad = np.radians(telemetry.gimbal_yaw_rel_deg)
        total_azimuth_rad = heading_rad + gimbal_yaw_rad + yaw_offset_rad

        # Ground intersection calculation (flat earth local tangent approximation)
        # pitch angle is negative below horizon
        sin_pitch = np.sin(abs(total_pitch_rad))
        if sin_pitch < 0.087:  # Pitch shallower than ~5 degrees cannot reliably intersect ground
            # Return max range clamp
            ground_dist_m = alt / np.tan(np.radians(10.0))
        else:
            ground_dist_m = alt / np.tan(abs(total_pitch_rad))

        slant_range_m = np.sqrt(alt**2 + ground_dist_m**2)

        # Mathematical Positional Uncertainty Model (CEP-95):
        # 1. Altimetric variance (approx +- 3m or 3% altitude)
        sigma_alt = max(2.5, alt * 0.03)
        # 2. Angular gimbal/IMU jitter variance (+- 0.8 deg)
        sigma_angle_rad = np.radians(0.8)
        # 3. Off-axis radial distortion increase
        off_axis_factor = 1.0 + 2.0 * (dx_norm**2 + dy_norm**2)

        # Longitudinal and lateral ground dispersion:
        # d(ground_dist)/d(pitch) = alt / sin^2(pitch)
        longitudinal_error_m = (alt / max(0.01, sin_pitch**2)) * sigma_angle_rad + (sigma_alt / max(0.01, np.tan(abs(total_pitch_rad))))
        lateral_error_m = slant_range_m * sigma_angle_rad

        # Circular Error Probable (CEP-95 ~= 2.08 * sigma_radial)
        cep_95_radius_m = float(np.clip(2.08 * np.sqrt((longitudinal_error_m**2 + lateral_error_m**2) / 2.0) * off_axis_factor, 8.0, 350.0))
        footprint_area_m2 = float(np.pi * cep_95_radius_m**2)

        # Direct WGS84 Geodetic projection (Great-circle destination)
        lat1 = np.radians(telemetry.latitude)
        lon1 = np.radians(telemetry.longitude)
        d_div_r = ground_dist_m / self.R

        target_lat_rad = np.arcsin(
            np.sin(lat1) * np.cos(d_div_r) +
            np.cos(lat1) * np.sin(d_div_r) * np.cos(total_azimuth_rad)
        )
        target_lon_rad = lon1 + np.arctan2(
            np.sin(total_azimuth_rad) * np.sin(d_div_r) * np.cos(lat1),
            np.cos(d_div_r) - np.sin(lat1) * np.sin(target_lat_rad)
        )

        target_lat = float(np.degrees(target_lat_rad))
        target_lon = float(np.degrees(target_lon_rad))

        meta = {
            "slant_range_m": round(float(slant_range_m), 1),
            "ground_distance_m": round(float(ground_dist_m), 1),
            "uncertainty_radius_m": round(cep_95_radius_m, 1),
            "footprint_area_m2": round(footprint_area_m2, 1),
            "line_of_sight_azimuth_deg": round(float(np.degrees(total_azimuth_rad) % 360), 1),
            "line_of_sight_pitch_deg": round(float(np.degrees(total_pitch_rad)), 1)
        }

        return target_lat, target_lon, ground_dist_m, cep_95_radius_m, meta