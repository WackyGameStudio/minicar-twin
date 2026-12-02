"""Unit tests for classical CV lane-center estimation."""

import numpy as np

from minicar_twin.drive.lane_cv import estimate_lane_steering


def _make_synthetic_lane_image(center_x: int, edge_x: int, with_crosswalk: bool = False) -> np.ndarray:
    img = np.full((480, 640, 3), (60, 62, 65), dtype=np.uint8)
    # Yellow center line (12 px wide)
    img[280:435, center_x - 6 : center_x + 6] = (225, 180, 50)
    # White right edge line (12 px wide)
    img[280:435, edge_x - 6 : edge_x + 6] = (230, 232, 235)
    if with_crosswalk:
        # Wide bright crosswalk bar across both lines; filter should ignore this band width > 36 px
        img[330:345, 120:520] = (235, 235, 235)
    return img


def test_lane_cv_tracks_centered_right_lane():
    # Center line at x=120, right edge at x=520 -> lane center at x=320 -> ~0 steer
    img = _make_synthetic_lane_image(120, 520)
    est = estimate_lane_steering(img)
    assert est.found
    assert abs(est.target_x_px - 320.0) < 8.0
    assert abs(est.steer_rad) < 0.03


def test_lane_cv_steers_left_when_lane_is_left():
    # Car drifted right -> lane markings shifted left in image (x=60 and x=460, mid=260 < 320) -> steer > 0 (left)
    img = _make_synthetic_lane_image(60, 460)
    est = estimate_lane_steering(img)
    assert est.found
    assert est.target_x_px < 280.0
    assert est.steer_rad > 0.10


def test_lane_cv_recovers_with_only_yellow_center_line():
    img = np.full((480, 640, 3), (60, 62, 65), dtype=np.uint8)
    img[280:435, 120:132] = (225, 180, 50)
    est = estimate_lane_steering(img)
    assert est.found
    assert est.center_x_px is not None
