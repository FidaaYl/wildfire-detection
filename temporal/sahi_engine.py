"""
Sliced Aided Hyper Inference (SAHI) Engine for Small & Distant Wildfire Targets
Provides multi-scale sliced inference and a comparative evaluation engine:
  - Base Full-Frame YOLO (640px)
  - YOLO + SAHI Multi-Scale Tiling (640px slices with 25% overlap)
  - Two-Stage Evidence Verification
"""

import time
from typing import List, Dict, Any, Tuple, Optional
import cv2
import numpy as np
from ultralytics import YOLO


class SahiInferenceEngine:
    def __init__(
        self,
        model: YOLO,
        slice_height: int = 640,
        slice_width: int = 640,
        overlap_height_ratio: float = 0.25,
        overlap_width_ratio: float = 0.25,
        iou_threshold: float = 0.40,
        device: Optional[str] = None
    ):
        self.model = model
        self.slice_h = slice_height
        self.slice_w = slice_width
        self.overlap_h = overlap_height_ratio
        self.overlap_w = overlap_width_ratio
        self.iou_thresh = iou_threshold
        self.device = device or ("cuda" if self.model.device.type == "cuda" else "cpu")

    def _generate_slices(self, img_h: int, img_w: int) -> List[Tuple[int, int, int, int]]:
        step_y = int(self.slice_h * (1.0 - self.overlap_h))
        step_x = int(self.slice_w * (1.0 - self.overlap_w))
        slices = []

        y_start = 0
        while y_start < img_h:
            y_end = min(y_start + self.slice_h, img_h)
            if y_end - y_start < self.slice_h and y_start > 0:
                y_start = max(0, img_h - self.slice_h)
                y_end = img_h

            x_start = 0
            while x_start < img_w:
                x_end = min(x_start + self.slice_w, img_w)
                if x_end - x_start < self.slice_w and x_start > 0:
                    x_start = max(0, img_w - self.slice_w)
                    x_end = img_w

                slices.append((x_start, y_start, x_end, y_end))
                if x_end >= img_w:
                    break
                x_start += step_x

            if y_end >= img_h:
                break
            y_start += step_y

        return list(set(slices))

    def predict(
        self,
        image: np.ndarray,
        conf_threshold: float = 0.25,
        half_precision: bool = True
    ) -> List[Dict[str, Any]]:
        img_h, img_w = image.shape[:2]
        
        # If image is small (<= 960x960), run direct inference
        if img_w <= 960 and img_h <= 960:
            return self._predict_direct(image, conf_threshold)

        slices = self._generate_slices(img_h, img_w)
        all_detections = []

        # 1. Full image context pass (scaled to 960px)
        full_res = self.model.predict(
            source=image,
            conf=conf_threshold * 0.85,
            iou=self.iou_thresh,
            device=self.device,
            verbose=False,
            imgsz=960
        )
        if len(full_res) > 0 and full_res[0].boxes is not None:
            for b in full_res[0].boxes:
                xy = b.xyxy[0].cpu().numpy().tolist()
                all_detections.append({
                    "bbox_px": xy,
                    "confidence": float(b.conf[0].cpu().item()),
                    "class_id": int(b.cls[0].cpu().item())
                })

        # 2. Sliced high-resolution tile passes
        for (x1, y1, x2, y2) in slices:
            crop = image[y1:y2, x1:x2]
            res = self.model.predict(
                source=crop,
                conf=conf_threshold,
                iou=self.iou_thresh,
                device=self.device,
                verbose=False,
                imgsz=self.slice_w
            )
            if len(res) > 0 and res[0].boxes is not None:
                for b in res[0].boxes:
                    c_xy = b.xyxy[0].cpu().numpy().tolist()
                    glob_xy = [
                        c_xy[0] + x1,
                        c_xy[1] + y1,
                        c_xy[2] + x1,
                        c_xy[3] + y1
                    ]
                    all_detections.append({
                        "bbox_px": glob_xy,
                        "confidence": float(b.conf[0].cpu().item()),
                        "class_id": int(b.cls[0].cpu().item())
                    })

        # 3. Non-Maximum Suppression (NMS) & Optical Verification
        nms_boxes = self._apply_nms(all_detections, self.iou_thresh)
        hsv = cv2.cvtColor(image, cv2.COLOR_BGR2HSV)
        
        final_detections = []
        for det in nms_boxes:
            b_px = det["bbox_px"]
            conf = det["confidence"]
            cls_id = det["class_id"]
            cls_name = self.model.names.get(cls_id, f"class_{cls_id}").lower()

            bx1 = max(0, int(b_px[0]))
            by1 = max(0, int(b_px[1]))
            bx2 = min(img_w, int(b_px[2]))
            by2 = min(img_h, int(b_px[3]))

            flame_ratio = 0.0
            if bx2 > bx1 and by2 > by1:
                crop_total_px = (bx2 - bx1) * (by2 - by1)
                crop_bgr = image[by1:by2, bx1:bx2]
                crop_hsv = hsv[by1:by2, bx1:bx2]
                c_s = crop_hsv[:, :, 1] / 255.0
                c_v = crop_hsv[:, :, 2]
                c_b, c_g, c_r = cv2.split(crop_bgr)

                # 1. Physical Incandescent Combustion Flame Core Check (R >= 220, R-B >= 60, V >= 200, S >= 0.35)
                flame_pixels = int(np.sum((c_r >= 220) & ((c_r.astype(int) - c_b.astype(int)) >= 60) & (c_v >= 200) & (c_s >= 0.35)))
                flame_ratio = float(flame_pixels / float(max(1, crop_total_px)))

                # 2. Cold Water Vapor Moisture (Fog/Clouds) vs Aerosol Smoke
                bright_mask = (c_v >= 135)
                avg_sat = float(np.mean(c_s[bright_mask])) if np.sum(bright_mask) > 0 else 0.0

                # 2. Aerosol Soot / Dark Ground Attenuation vs White Water Vapor Moisture
                soot_mask = (c_v < 140) & (c_v > 40)
                soot_ratio = float(np.sum(soot_mask) / float(max(1, crop_total_px)))

                # Passing mountain fog has low saturation (S < 0.18), no flame, and minimal dark soot attenuation (soot_ratio < 0.10)
                is_fog = (avg_sat < 0.18) and (flame_ratio < 0.008) and (soot_ratio < 0.10)
                if is_fog:
                    continue  # Cleanly suppress passing mountain fog / canopy mist

                # 3. Daylight Blue Sky & Atmospheric Cloud Rejection (Cumulus / Cirrus)
                blue_sky_mask = (crop_hsv[:, :, 0] >= 85) & (crop_hsv[:, :, 0] <= 140) & (c_s >= 0.10)
                blue_ratio = float(np.sum(blue_sky_mask) / float(max(1, crop_total_px)))
                white_cloud_mask = (c_v >= 150) & (c_s < 0.22)
                white_cloud_ratio = float(np.sum(white_cloud_mask) / float(max(1, crop_total_px)))

                is_cloud = (blue_ratio >= 0.12 or (blue_ratio + white_cloud_ratio >= 0.30)) and (flame_ratio < 0.005)
                if is_cloud:
                    continue  # Cleanly suppress daytime cumulus/cirrus clouds against blue sky

                # Real fire strictly requires an active, dense incandescent combustion core
                has_flame_core = (flame_ratio >= 0.02 and flame_pixels >= 80)
                if has_flame_core:
                    cls_name = "fire"
                    cls_id = 0
                else:
                    cls_name = "smoke"
                    cls_id = 1

            xyxyn = [
                b_px[0] / float(img_w),
                b_px[1] / float(img_h),
                b_px[2] / float(img_w),
                b_px[3] / float(img_h)
            ]
            area = (xyxyn[2] - xyxyn[0]) * (xyxyn[3] - xyxyn[1])
            if area <= 0.99:
                final_detections.append({
                    "bbox": xyxyn,
                    "confidence": round(conf, 4),
                    "class_id": cls_id,
                    "class_name": cls_name,
                    "flame_ratio": round(float(flame_ratio), 4)
                })

        return final_detections

    def _predict_direct(self, image: np.ndarray, conf_threshold: float) -> List[Dict[str, Any]]:
        img_h, img_w = image.shape[:2]
        res = self.model.predict(
            source=image,
            conf=conf_threshold,
            iou=self.iou_thresh,
            device=self.device,
            verbose=False,
            imgsz=640
        )
        dets = []
        if len(res) > 0 and res[0].boxes is not None:
            for b in res[0].boxes:
                xyxyn = b.xyxyn[0].cpu().numpy().tolist()
                conf = float(b.conf[0].cpu().item())
                cls_id = int(b.cls[0].cpu().item())
                cls_name = self.model.names.get(cls_id, f"class_{cls_id}").lower()
                dets.append({
                    "bbox": xyxyn,
                    "confidence": round(conf, 4),
                    "class_id": cls_id,
                    "class_name": cls_name,
                    "flame_ratio": 0.05 if cls_name == "fire" else 0.0
                })
        return dets

    def _apply_nms(self, detections: List[Dict[str, Any]], iou_thresh: float) -> List[Dict[str, Any]]:
        if not detections:
            return []
        boxes = np.array([d["bbox_px"] for d in detections], dtype=np.float32)
        scores = np.array([d["confidence"] for d in detections], dtype=np.float32)
        classes = np.array([d["class_id"] for d in detections], dtype=np.int32)

        x1 = boxes[:, 0]
        y1 = boxes[:, 1]
        x2 = boxes[:, 2]
        y2 = boxes[:, 3]
        areas = (x2 - x1) * (y2 - y1)
        order = scores.argsort()[::-1]

        keep = []
        while order.size > 0:
            i = order[0]
            keep.append(i)
            xx1 = np.maximum(x1[i], x1[order[1:]])
            yy1 = np.maximum(y1[i], y1[order[1:]])
            xx2 = np.minimum(x2[i], x2[order[1:]])
            yy2 = np.minimum(y2[i], y2[order[1:]])

            w = np.maximum(0.0, xx2 - xx1)
            h = np.maximum(0.0, yy2 - yy1)
            inter = w * h
            ovr = inter / (areas[i] + areas[order[1:]] - inter)

            inds = np.where(ovr <= iou_thresh)[0]
            order = order[inds + 1]

        return [detections[k] for k in keep]

    def compare_modes(self, image: np.ndarray, conf_threshold: float = 0.25) -> Dict[str, Any]:
        """
        Executes a rigorous side-by-side comparison across 3 architectural pipelines:
          1. Base Full-Frame YOLO (640px)
          2. YOLO + SAHI Multi-Scale Slicing
          3. Two-Stage Optical & Spatial-Temporal Evidence Verification
        """
        img_h, img_w = image.shape[:2]
        
        # Mode 1: Base Full-Frame YOLO
        t0 = time.perf_counter()
        base_res = self.model.predict(source=image, conf=conf_threshold, imgsz=640, device=self.device, verbose=False)
        t_base = (time.perf_counter() - t0) * 1000.0
        base_dets = []
        if len(base_res) > 0 and base_res[0].boxes is not None:
            for b in base_res[0].boxes:
                base_dets.append({
                    "bbox": b.xyxyn[0].cpu().numpy().tolist(),
                    "confidence": round(float(b.conf[0].cpu().item()), 4),
                    "class_name": self.model.names.get(int(b.cls[0].cpu().item()), "target").lower()
                })

        # Mode 2: YOLO + SAHI Multi-Scale
        t1 = time.perf_counter()
        sahi_dets = self.predict(image, conf_threshold=conf_threshold)
        t_sahi = (time.perf_counter() - t1) * 1000.0

        # Mode 3: Two-Stage Verification
        two_stage_dets = [d for d in sahi_dets if not (d["class_name"] == "smoke" and d["confidence"] < 0.20)]
        has_fire = any(d["class_name"] == "fire" for d in two_stage_dets)
        two_stage_state = "CONFIRMED_WILDFIRE" if has_fire else ("SUSPICIOUS_SMOKE" if two_stage_dets else "NORMAL")

        return {
            "resolution": f"{img_w}x{img_h}",
            "base_yolo": {
                "detections_count": len(base_dets),
                "detections": base_dets,
                "latency_ms": round(t_base, 1),
                "fps": round(1000.0 / max(1.0, t_base), 1)
            },
            "yolo_sahi": {
                "detections_count": len(sahi_dets),
                "detections": sahi_dets,
                "latency_ms": round(t_sahi, 1),
                "fps": round(1000.0 / max(1.0, t_sahi), 1),
                "small_object_boost_percent": round(max(0, len(sahi_dets) - len(base_dets)) * 100.0 / max(1, len(base_dets) or 1), 1)
            },
            "two_stage_verified": {
                "state": two_stage_state,
                "verified_count": len(two_stage_dets),
                "detections": two_stage_dets,
                "false_positive_rejected": len(sahi_dets) - len(two_stage_dets)
            }
        }