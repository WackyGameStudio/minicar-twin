"""Classical computer-vision lane-center estimator and Pure Pursuit steering controller."""

from __future__ import annotations

import math
from dataclasses import dataclass

import numpy as np


@dataclass(frozen=True)
class LaneEstimate:
    found: bool
    steer_rad: float
    target_x_px: float
    error_px: float
    center_x_px: float | None
    edge_x_px: float | None


def _find_narrow_white_right_edge(white_mask_row_band: np.ndarray, min_x: int, max_x: int) -> float | None:
    """Detect narrow right-edge lane line while rejecting wide stop lines and crosswalk bars."""
    col_fraction = white_mask_row_band.mean(axis=0)
    active = col_fraction > 0.18
    best_center: float | None = None
    best_score = -1.0

    x = max(0, min_x)
    end = min(white_mask_row_band.shape[1], max_x)
    while x < end:
        if not active[x]:
            x += 1
            continue
        start = x
        while x < end and active[x]:
            x += 1
        width = x - start
        # Reject crosswalks / stop lines (> 36 px wide) and single-pixel noise (< 2 px)
        if 2 <= width <= 36:
            center = 0.5 * (start + x - 1)
            score = float(col_fraction[start:x].sum())
            if score > best_score:
                best_score = score
                best_center = center
    return best_center


def estimate_lane_steering(
    rgb: np.ndarray,
    *,
    max_steer_rad: float = math.radians(28.0),
    gain_p: float = 0.95,
    half_lane_px_near: float = 260.0,
    half_lane_px_far: float = 195.0,
) -> LaneEstimate:
    """Estimate steering angle to track the right-hand lane center from a 640x480 RGB frame."""
    h, w, _ = rgb.shape
    cx = 0.5 * w

    # Below perimeter walls and inside road surface (~0.18-0.38 m ahead of camera).
    bands = [
        (int(0.60 * h), int(0.74 * h), 0.58, half_lane_px_far),
        (int(0.74 * h), int(0.88 * h), 0.42, half_lane_px_near),
    ]

    weighted_target = 0.0
    total_w = 0.0
    last_center_x: float | None = None
    last_edge_x: float | None = None

    for y0, y1, band_weight, half_lane in bands:
        roi = rgb[y0:y1].astype(np.int16)
        r = roi[:, :, 0]
        g = roi[:, :, 1]
        b = roi[:, :, 2]
        luma = (r + g + b) / 3.0

        # Yellow center-line mask (handles warm DR and cool holdout styles)
        yellow_mask = (r > 115) & ((r - b) > 35) & ((g - b) > 18) & (r >= g - 15)
        # Bright neutral white mask for right-edge marking
        white_mask = (luma > 155) & (np.abs(r - b) < 35) & (np.abs(g - b) < 35)

        yellow_cols = yellow_mask[:, int(0.02 * w) : int(0.82 * w)].mean(axis=0)
        c_x: float | None = None
        if yellow_cols.max() > 0.10:
            peak = int(np.argmax(yellow_cols)) + int(0.02 * w)
            lo = max(0, peak - 28)
            hi = min(w, peak + 28)
            sub = yellow_mask[:, lo:hi].mean(axis=0)
            xs = np.arange(lo, hi, dtype=np.float64)
            c_x = float((xs * sub).sum() / (sub.sum() + 1e-6))

        # Search right of center line (or right half if center line in dash gap) for narrow white edge line
        edge_min = int(c_x + 40) if c_x is not None else int(0.50 * w)
        e_x = _find_narrow_white_right_edge(white_mask, edge_min, int(0.98 * w))

        if c_x is not None and e_x is not None and (e_x - c_x) >= 100.0:
            target = 0.5 * (c_x + e_x)
        elif c_x is not None:
            target = c_x + half_lane
        elif e_x is not None:
            target = e_x - half_lane
        else:
            continue

        weighted_target += band_weight * target
        total_w += band_weight
        last_center_x = c_x
        last_edge_x = e_x

    if total_w <= 0.0:
        return LaneEstimate(
            found=False,
            steer_rad=0.0,
            target_x_px=cx,
            error_px=0.0,
            center_x_px=None,
            edge_x_px=None,
        )

    target_x = weighted_target / total_w
    err_px = cx - target_x  # +ve when lane center is left of image center -> steer left (+ve)
    err_norm = err_px / cx
    steer = float(np.clip(gain_p * err_norm, -max_steer_rad, max_steer_rad))
    return LaneEstimate(
        found=True,
        steer_rad=steer,
        target_x_px=target_x,
        error_px=err_px,
        center_x_px=last_center_x,
        edge_x_px=last_edge_x,
    )
