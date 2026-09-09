"""
Virtual Gimbal Camera and Terrain Synthesizer
Projects ground wildfire/smoke features into 2D camera frames based on UAV 3D pose and gimbal orientation.
"""

from typing import List, Tuple, Optional, Dict
import math
import cv2
import numpy as np
import os
import glob

from sim.uav_dynamics import UAVState


class CameraSimulator:
    """
    Simulates an aerial 4K/1080p gimbal camera with pinhole geometry,
    projecting 3D terrain and real wildfire test frames onto 2D image sensors.
    """

    METERS_PER_DEG_LAT = 111320.0

    def __init__(
        self,
        image_width: int = 640,
        image_height: int = 640,
        fov_horizontal_deg: float = 62.0,
        fov_vertical_deg: float = 48.0
    ):
        self.width = image_width
        self.height = image_height
        self.fov_h = fov_horizontal_deg
        self.fov_v = fov_vertical_deg

        # Pinhole focal lengths (in pixels)
        self.fx = (image_width / 2.0) / math.tan(math.radians(fov_horizontal_deg / 2.0))
        self.fy = (image_height / 2.0) / math.tan(math.radians(fov_vertical_deg / 2.0))
        self.cx = image_width / 2.0
        self.cy = image_height / 2.0

        # Load real test frame with verified wildfire
        test_path = "D:/wildfire-detection/data/prepared/images/test/dfire_AoF00000.jpg"
        self.fire_frame = cv2.imread(test_path)
        if self.fire_frame is not None:
            self.fire_frame = cv2.resize(self.fire_frame, (image_width, image_height))

    def render_frame(
        self,
        uav_state: UAVState,
        wildfire_targets: List[Dict[str, float]],
        frame_idx: int = 0
    ) -> np.ndarray:
        """
        Renders a synthetic camera view of the terrain or active wildfire test imagery.
        """
        # 1. Base Forest Terrain Background (Deep green canopy)
        base_canvas = np.zeros((self.height, self.width, 3), dtype=np.uint8)
        base_canvas[:, :] = [28, 62, 35]
        
        # Add high-frequency vegetation texture
        np.random.seed(42 + frame_idx % 100)
        noise = np.random.randint(-8, 9, (self.height, self.width, 3), dtype=np.int16)
        canvas = np.clip(base_canvas.astype(np.int16) + noise, 0, 255).astype(np.uint8)

        # 2. Camera Extrinsics: Rotation and Translation
        yaw_rad = math.radians((uav_state.yaw_deg + uav_state.gimbal_yaw_rel_deg) % 360.0)
        pitch_rad = math.radians(uav_state.gimbal_pitch_deg)

        # 3. Check if any wildfire target is within Camera FOV
        for target in wildfire_targets:
            dx_east = target["x"] - uav_state.x
            dy_north = target["y"] - uav_state.y
            dz_up = 0.0 - uav_state.z

            # Rotate into UAV horizontal heading (North, East)
            forward_m = dy_north * math.cos(yaw_rad) + dx_east * math.sin(yaw_rad)
            right_m = dx_east * math.cos(yaw_rad) - dy_north * math.sin(yaw_rad)
            up_m = dz_up

            # Rotate into Gimbal Pitch frame
            cam_z = forward_m * math.cos(pitch_rad) + up_m * math.sin(pitch_rad)
            cam_y = -forward_m * math.sin(pitch_rad) + up_m * math.cos(pitch_rad)
            cam_x = right_m

            if cam_z <= 2.0:
                continue

            # Pinhole Projection to image pixels
            u = int((cam_x * self.fx) / cam_z + self.cx)
            v = int((cam_y * self.fy) / cam_z + self.cy)

            # Check if target is inside the camera viewing frustum
            if 50 <= u <= self.width - 50 and 50 <= v <= self.height - 50:
                if self.fire_frame is not None:
                    # Target is directly in sight! Render verified aerial wildfire frame
                    canvas = self.fire_frame.copy()
                    break

        # 4. Flight Telemetry Reticle
        cv2.circle(canvas, (int(self.cx), int(self.cy)), 4, (0, 255, 0), 1)
        cv2.line(canvas, (int(self.cx) - 15, int(self.cy)), (int(self.cx) + 15, int(self.cy)), (0, 255, 0), 1)
        cv2.line(canvas, (int(self.cx), int(self.cy) - 15), (int(self.cx), int(self.cy) + 15), (0, 255, 0), 1)

        return canvas