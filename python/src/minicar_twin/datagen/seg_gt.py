"""Pure-NumPy depth-based occlusion filtering and camera-frame lane segmentation GT."""

from __future__ import annotations

import math

import numpy as np

from minicar_twin.datagen.projector import CameraIntrinsics, YoloBox


def compute_box_occlusion(
    box: YoloBox,
    depth_mm: np.ndarray,
    cam: CameraIntrinsics,
    *,
    margin_m: float = 0.12,
) -> float:
    """Estimate fraction [0, 1] of projected bbox occluded by closer foreground geometry."""
    h, w = depth_mm.shape[:2]
    x1, y1, x2, y2 = box.to_xyxy_px(w, h)
    x1 = max(0, min(w - 1, x1))
    x2 = max(x1 + 1, min(w, x2))
    y1 = max(0, min(h - 1, y1))
    y2 = max(y1 + 1, min(h, y2))

    patch_m = depth_mm[y1:y2, x1:x2].astype(np.float64) * 0.001
    valid = patch_m > 0.05
    if not np.any(valid):
        return 0.0
    occluded = valid & (patch_m < (box.depth_m - margin_m))
    return float(occluded.sum() / patch_m.size)


def project_mat_labels_to_camera(
    mat_label: np.ndarray,
    mat_size_m: tuple[float, float],
    px_per_m: int,
    *,
    car_x: float,
    car_y: float,
    car_yaw: float,
    cam: CameraIntrinsics,
    depth_mm: np.ndarray | None = None,
    foreground_margin_m: float = 0.10,
) -> np.ndarray:
    """Project track mat_label.png (MatLabel IDs) into camera view with optional depth foreground masking."""
    h_img, w_img = cam.height, cam.width
    us = np.arange(w_img, dtype=np.float64)
    vs = np.arange(h_img, dtype=np.float64)
    ug, vg = np.meshgrid(us, vs)

    # Camera normalized ray (x forward, y left, z up in camera optical/ROS frame)
    ry_cam = -(ug - cam.cx) / cam.fx
    rz_cam = -(vg - cam.cy) / cam.fy

    p = math.radians(cam.mount_pitch_deg)
    cp = math.cos(p)
    sp = math.sin(p)

    # Rotate ray by -pitch from camera frame into vehicle base_link frame
    bx_dir = cp * 1.0 + sp * rz_cam
    by_dir = ry_cam
    bz_dir = -sp * 1.0 + cp * rz_cam

    # Intersect ray from (mount_x, mount_y, mount_z) with ground plane z = 0
    hits_ground = bz_dir < -1e-4
    t = np.where(hits_ground, -cam.mount_z / np.where(hits_ground, bz_dir, -1.0), -1.0)
    hits_ground &= (t > 0.05) & (t < 12.0)

    bx = cam.mount_x + t * bx_dir
    by = cam.mount_y + t * by_dir

    cy = math.cos(car_yaw)
    sy = math.sin(car_yaw)
    wx = car_x + cy * bx - sy * by
    wy = car_y + sy * bx + cy * by

    half_w, half_h = 0.5 * mat_size_m[0], 0.5 * mat_size_m[1]
    cols = np.floor((wx + half_w) * px_per_m).astype(np.int32)
    rows = np.floor((half_h - wy) * px_per_m).astype(np.int32)

    mh, mw = mat_label.shape[:2]
    in_mat = hits_ground & (cols >= 0) & (cols < mw) & (rows >= 0) & (rows < mh)
    cols_clip = np.clip(cols, 0, mw - 1)
    rows_clip = np.clip(rows, 0, mh - 1)

    seg = np.where(in_mat, mat_label[rows_clip, cols_clip], 0).astype(np.uint8)

    if depth_mm is not None:
        # Ground plane camera-Z depth is t * 1.0 (in metres)
        depth_m = depth_mm.astype(np.float64) * 0.001
        fg_occluded = (depth_m > 0.05) & (depth_m < (t - foreground_margin_m))
        seg[fg_occluded] = 0

    return seg
