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


def test_lane_cv_rejects_wide_wall_artifact_and_temporal_jump():
    img = np.full((480, 640, 3), (60, 62, 65), dtype=np.uint8)
    # Bright wide white wall band at top of road region (above bx=0.84 m, v < 230) and wide outer glare
    img[180:240, :] = (230, 230, 228)
    img[280:435, 500:630] = (230, 230, 228)  # wide white wall blob (> 0.075 m in BEV)
    img[280:435, 70:82] = (225, 180, 50)     # valid yellow center line (~+0.20 m in BEV)
    est = estimate_lane_steering(img, prev_lane_y=0.0)
    assert est.found
    assert est.edge_x_px is None
    assert abs(est.steer_rad) < 0.12


def test_lane_cv_detects_bev_stop_line():
    from minicar_twin.drive.lane_cv import BEVCameraConfig, _project_ground_point, detect_stop_line_bev

    cfg = BEVCameraConfig()
    img = _make_synthetic_lane_image(120, 520)
    # Draw a 4.5 cm transverse white stop bar at bx = 0.65..0.695 m across ego lane
    p0 = _project_ground_point(0.70, 0.16, cfg)
    p1 = _project_ground_point(0.65, -0.16, cfg)
    assert p0 is not None and p1 is not None
    u0, v0 = int(round(p0[0])), int(round(p0[1]))
    u1, v1 = int(round(p1[0])), int(round(p1[1]))
    img[min(v0, v1) : max(v0, v1) + 1, min(u0, u1) : max(u0, u1) + 1] = (232, 232, 232)

    stop_x = detect_stop_line_bev(img, lane_y_m=0.0, cfg=cfg)
    assert stop_x is not None
    assert 0.60 <= stop_x <= 0.76
