"""Metric Bird's-Eye-View (BEV) lane tracker, stop-line detector, and Pure Pursuit controller."""

from __future__ import annotations

import math
from dataclasses import dataclass
from functools import lru_cache

import numpy as np


@dataclass(frozen=True)
class BEVCameraConfig:
    """Pinhole + mounting geometry matching vehicles/minicar.json (ROS base_link)."""

    width: int = 640
    height: int = 480
    fx: float = 320.0
    fy: float = 320.0
    cx: float = 320.0
    cy: float = 240.0
    mount_x: float = 0.34
    mount_y: float = 0.0
    mount_z: float = 0.16
    mount_pitch_deg: float = 20.0


@dataclass(frozen=True)
class LaneEstimate:
    found: bool
    steer_rad: float
    target_x_px: float
    error_px: float
    center_x_px: float | None
    edge_x_px: float | None
    target_y_m: float = 0.0
    lookahead_x_m: float = 0.60
    stop_line_x_m: float | None = None


@lru_cache(maxsize=4)
def _bev_lookup(
    width: int,
    height: int,
    fx: float,
    fy: float,
    cx: float,
    cy: float,
    mount_x: float,
    mount_y: float,
    mount_z: float,
    mount_pitch_deg: float,
    x_min: float = 0.46,
    x_max: float = 0.90,
    dx: float = 0.01,
    y_min: float = -0.55,
    y_max: float = 0.55,
    dy: float = 0.005,
) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    """Precompute ground-plane BEV sampling indices (u_idx, v_idx, valid, xs, ys)."""
    xs = np.arange(x_min, x_max + 1e-9, dx, dtype=np.float64)
    ys = np.arange(y_min, y_max + 1e-9, dy, dtype=np.float64)
    bx, by = np.meshgrid(xs, ys, indexing="ij")  # (Nx, Ny), +x forward, +y left

    dx_c = bx - mount_x
    dy_c = by - mount_y
    dz_c = -mount_z

    p = math.radians(mount_pitch_deg)
    cp = math.cos(p)
    sp = math.sin(p)
    cx_ros = cp * dx_c - sp * dz_c
    cy_ros = dy_c
    cz_ros = sp * dx_c + cp * dz_c

    valid = cx_ros > 0.08
    z_safe = np.where(valid, cx_ros, 1.0)
    u = np.rint(fx * (-cy_ros / z_safe) + cx).astype(np.int32)
    v = np.rint(fy * (-cz_ros / z_safe) + cy).astype(np.int32)

    valid &= (u >= 0) & (u < width) & (v >= 0) & (v < height)
    u_clip = np.clip(u, 0, width - 1)
    v_clip = np.clip(v, 0, height - 1)
    return u_clip, v_clip, valid, xs, ys


def _project_ground_point(bx: float, by: float, cfg: BEVCameraConfig) -> tuple[float, float] | None:
    dx_c = bx - cfg.mount_x
    dy_c = by - cfg.mount_y
    dz_c = -cfg.mount_z
    p = math.radians(cfg.mount_pitch_deg)
    cp = math.cos(p)
    sp = math.sin(p)
    cx_ros = cp * dx_c - sp * dz_c
    if cx_ros <= 0.05:
        return None
    cy_ros = dy_c
    cz_ros = sp * dx_c + cp * dz_c
    u = cfg.fx * (-cy_ros / cx_ros) + cfg.cx
    v = cfg.fy * (-cz_ros / cx_ros) + cfg.cy
    return u, v


def _warp_ground_bev(rgb: np.ndarray, cfg: BEVCameraConfig) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    """Sample RGB frame onto metric ground BEV grid (Nx, Ny, 3) with +y left (descending col index)."""
    u_idx, v_idx, valid, xs, ys = _bev_lookup(
        cfg.width,
        cfg.height,
        cfg.fx,
        cfg.fy,
        cfg.cx,
        cfg.cy,
        cfg.mount_x,
        cfg.mount_y,
        cfg.mount_z,
        cfg.mount_pitch_deg,
    )
    bev = rgb[v_idx, u_idx].astype(np.int16)
    bev[~valid] = 0
    return bev, valid, xs, ys


def _find_narrow_white_right_edge_bev(
    white_band: np.ndarray,
    valid_band: np.ndarray,
    ys: np.ndarray,
    dy: float,
    max_y_m: float,
    min_width_m: float = 0.006,
    max_width_m: float = 0.075,
) -> float | None:
    """Find narrow longitudinal right-edge line in BEV (y <= max_y_m), rejecting wide walls/crosswalks."""
    valid_cols = valid_band.mean(axis=0) > 0.5
    col_fraction = np.where(valid_cols, white_band.mean(axis=0), 0.0)
    active = (col_fraction > 0.12) & (ys <= max_y_m)

    best_y: float | None = None
    best_score = -1.0
    n_cols = len(ys)
    j = 0
    while j < n_cols:
        if not active[j]:
            j += 1
            continue
        start = j
        while j < n_cols and active[j]:
            j += 1
        width_m = (j - start) * dy
        if min_width_m <= width_m <= max_width_m:
            weights = col_fraction[start:j]
            y_c = float((ys[start:j] * weights).sum() / (weights.sum() + 1e-9))
            score = float(weights.sum())
            if score > best_score:
                best_score = score
                best_y = y_c
    return best_y


def detect_stop_line_bev(
    rgb: np.ndarray,
    *,
    lane_y_m: float = 0.0,
    cfg: BEVCameraConfig | None = None,
) -> float | None:
    """Detect nearest solid transverse stop line across ego lane in BEV; return bx (m) or None."""
    h, w, _ = rgb.shape
    cam = cfg or BEVCameraConfig(width=w, height=h)
    bev, valid, xs, ys = _warp_ground_bev(rgb, cam)

    r = bev[:, :, 0]
    g = bev[:, :, 1]
    b = bev[:, :, 2]
    luma = (r + g + b) / 3.0
    white = valid & (luma > 165) & (np.abs(r - b) < 35) & (np.abs(g - b) < 35)

    # Scan ego-lane corridor (width ~0.26 m) avoiding longitudinal center/edge lines
    corridor = (ys >= lane_y_m - 0.13) & (ys <= lane_y_m + 0.13)
    if not np.any(corridor):
        return None
    row_fill = white[:, corridor].mean(axis=1)
    dx = float(xs[1] - xs[0])
    active = row_fill >= 0.52

    i = 0
    n_rows = len(xs)
    while i < n_rows:
        if not active[i]:
            i += 1
            continue
        start = i
        while i < n_rows and active[i]:
            i += 1
        bar_len_m = (i - start) * dx
        # Stop line is 4-6 cm thick; reject longitudinal smudges or broad crosswalk blocks
        if 0.02 <= bar_len_m <= 0.10:
            # Verify it is not a zebra crosswalk (which has alternating gaps along y)
            bar_cols = white[start:i, corridor].mean(axis=0)
            if float((bar_cols > 0.35).mean()) >= 0.65:
                return float(0.5 * (xs[start] + xs[i - 1]))
    return None


def estimate_lane_steering(
    rgb: np.ndarray,
    *,
    wheelbase_m: float = 0.26,
    max_steer_rad: float = math.radians(28.0),
    half_lane_m: float = 0.20,
    prev_lane_y: float | None = None,
    cfg: BEVCameraConfig | None = None,
) -> LaneEstimate:
    """Estimate geometric Pure Pursuit steering from metric ground BEV (640x480 RGB)."""
    h, w, _ = rgb.shape
    cam = cfg or BEVCameraConfig(width=w, height=h)
    bev, valid, xs, ys = _warp_ground_bev(rgb, cam)
    dy = float(ys[1] - ys[0])

    r = bev[:, :, 0]
    g = bev[:, :, 1]
    b = bev[:, :, 2]
    luma = (r + g + b) / 3.0

    # Yellow center line & neutral white right-edge line masks
    yellow = valid & (r > 115) & ((r - b) > 35) & ((g - b) > 18) & (r >= g - 15)
    white = valid & (luma > 155) & (np.abs(r - b) < 35) & (np.abs(g - b) < 35)

    # Thin metric lookahead slices (0.05-0.08 m deep) avoid perspective smearing on curves and vertical lines
    bands = [
        (0.47, 0.52, 0.18),
        (0.52, 0.58, 0.24),
        (0.58, 0.65, 0.26),
        (0.65, 0.74, 0.20),
        (0.74, 0.84, 0.12),
    ]

    weighted_y = 0.0
    weighted_x = 0.0
    total_w = 0.0
    last_center_y: float | None = None
    last_edge_y: float | None = None
    near_y: float | None = None

    for x0, x1, band_w in bands:
        row_mask = (xs >= x0) & (xs < x1)
        if not np.any(row_mask):
            continue
        y_band = yellow[row_mask]
        w_band = white[row_mask]
        v_band = valid[row_mask]

        # Skip slices crossing a zebra crosswalk or full-width stop bar (prevents locking onto crosswalk bars)
        road_corridor = (ys >= -0.35) & (ys <= 0.35)
        if float(w_band[:, road_corridor].mean()) > 0.18:
            continue

        # Yellow center line search across reasonable lateral span
        search_y = (ys >= -0.35) & (ys <= 0.48)
        y_cols = np.where(search_y, y_band.mean(axis=0), 0.0)
        c_y: float | None = None
        if y_cols.max() > 0.15:
            peak_idx = int(np.argmax(y_cols))
            lo_y = ys[peak_idx] - 0.06
            hi_y = ys[peak_idx] + 0.06
            win = (ys >= lo_y) & (ys <= hi_y)
            sub = y_cols[win]
            c_y = float((ys[win] * sub).sum() / (sub.sum() + 1e-9))

        # Right-edge white line must lie to the right (smaller y) of center line
        edge_max_y = (c_y - 0.18) if c_y is not None else 0.08
        e_y = _find_narrow_white_right_edge_bev(w_band, v_band, ys, dy, max_y_m=edge_max_y)

        # Pair consistency check: physical lane width is 0.40 m (allow perspective tolerance 0.22..0.52 m)
        cand_y: float | None = None
        if c_y is not None and e_y is not None and 0.22 <= (c_y - e_y) <= 0.52:
            cand_y = 0.5 * (c_y + e_y)
        elif c_y is not None:
            cand_y = c_y - half_lane_m
        elif e_y is not None:
            cand_y = e_y + half_lane_m

        if cand_y is None:
            continue

        # Temporal jump gating when relying on single line fallback
        if (c_y is None or e_y is None) and prev_lane_y is not None and abs(cand_y - prev_lane_y) > 0.16:
            continue

        bx_mid = 0.5 * (x0 + x1)
        weighted_y += band_w * cand_y
        weighted_x += band_w * bx_mid
        total_w += band_w
        if near_y is None:
            near_y = cand_y
        last_center_y = c_y
        last_edge_y = e_y

    if total_w <= 0.0:
        return LaneEstimate(
            found=False,
            steer_rad=0.0,
            target_x_px=cam.cx,
            error_px=0.0,
            center_x_px=None,
            edge_x_px=None,
            target_y_m=0.0,
            lookahead_x_m=0.60,
            stop_line_x_m=None,
        )

    x_la = weighted_x / total_w
    y_la = weighted_y / total_w
    y_cte = near_y if near_y is not None else y_la

    # Geometric Pure Pursuit + mild Stanley cross-track damping for tight curves
    pp_steer = math.atan2(2.0 * wheelbase_m * y_la, x_la * x_la + y_la * y_la)
    cte_steer = 0.55 * math.atan2(y_cte, 0.55)
    steer = float(np.clip(pp_steer + cte_steer, -max_steer_rad, max_steer_rad))

    proj_target = _project_ground_point(x_la, y_la, cam)
    target_x_px = proj_target[0] if proj_target is not None else cam.cx
    err_px = cam.cx - target_x_px

    center_x_px: float | None = None
    if last_center_y is not None:
        pc = _project_ground_point(x_la, last_center_y, cam)
        if pc is not None:
            center_x_px = pc[0]

    edge_x_px: float | None = None
    if last_edge_y is not None:
        pe = _project_ground_point(x_la, last_edge_y, cam)
        if pe is not None:
            edge_x_px = pe[0]

    stop_line_x_m = detect_stop_line_bev(rgb, lane_y_m=y_cte, cfg=cam)

    return LaneEstimate(
        found=True,
        steer_rad=steer,
        target_x_px=float(target_x_px),
        error_px=float(err_px),
        center_x_px=center_x_px,
        edge_x_px=edge_x_px,
        target_y_m=float(y_la),
        lookahead_x_m=float(x_la),
        stop_line_x_m=stop_line_x_m,
    )
