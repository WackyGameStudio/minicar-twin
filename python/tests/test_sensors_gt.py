"""Unit tests for depth occlusion filtering, lane seg GT projection, and plumb_bob distortion."""

import numpy as np

from minicar_twin.datagen.projector import (
    CameraIntrinsics,
    distort_yolo_boxes,
    project_props_to_yolo,
)
from minicar_twin.datagen.seg_gt import compute_box_occlusion, project_mat_labels_to_camera
from minicar_twin.datagen.sensor_effects import apply_camera_degradation, apply_plumb_bob_distortion
from minicar_twin.paths import LAYOUTS_DIR, VEHICLES_DIR
from minicar_twin.track import load_layout
from minicar_twin.track.bake import bake
from minicar_twin.track.labels import MatLabel
from minicar_twin.track.schema import load_style
from minicar_twin.paths import STYLES_DIR


def test_depth_occlusion_filters_occluded_prop():
    layout = load_layout(LAYOUTS_DIR / "ring.json")
    cam = CameraIntrinsics.from_vehicle_json(VEHICLES_DIR / "minicar.json")
    road = layout.road("main").road
    pose = road.pose_at(0.30).offset(-0.20)

    unoccluded = project_props_to_yolo(
        layout, car_x=pose.x, car_y=pose.y, car_yaw=pose.heading, cam=cam, traffic_light_state="red"
    )
    assert len(unoccluded) == 1
    b = unoccluded[0]

    # Put a solid foreground occluder at 0.50 m inside the projected bbox
    depth_mm = np.full((cam.height, cam.width), 4000, dtype=np.uint16)
    x1, y1, x2, y2 = b.to_xyxy_px(cam.width, cam.height)
    depth_mm[max(0, y1) : min(cam.height, y2), max(0, x1) : min(cam.width, x2)] = 500
    occ = compute_box_occlusion(b, depth_mm, cam)
    assert occ > 0.90

    filtered = project_props_to_yolo(
        layout,
        car_x=pose.x,
        car_y=pose.y,
        car_yaw=pose.heading,
        cam=cam,
        traffic_light_state="red",
        depth_mm=depth_mm,
        max_occlusion=0.75,
    )
    assert len(filtered) == 0


def test_mat_label_projection_and_plumb_bob_distortion():
    layout = load_layout(LAYOUTS_DIR / "ring.json")
    style = load_style(STYLES_DIR / "default.json")
    cam = CameraIntrinsics.from_vehicle_json(VEHICLES_DIR / "minicar.json")
    baked = bake(layout, style, px_per_m=64)
    road = layout.road("main").road
    pose = road.pose_at(0.40).offset(-0.20)

    seg = project_mat_labels_to_camera(
        baked.label,
        layout.mat_size,
        baked.px_per_m,
        car_x=pose.x,
        car_y=pose.y,
        car_yaw=pose.heading,
        cam=cam,
    )
    assert seg.shape == (cam.height, cam.width)
    assert int((seg == int(MatLabel.ROAD)).sum()) > 1000
    assert int((seg == int(MatLabel.LANE_SOLID)).sum()) > 50 or int((seg == int(MatLabel.LANE_DASHED)).sum()) > 50

    # Foreground depth obstacle should mask out ground label underneath it (ground depth ~0.25m)
    depth_mm = np.full((cam.height, cam.width), 5000, dtype=np.uint16)
    depth_mm[320:360, 280:360] = 100
    seg_fg = project_mat_labels_to_camera(
        baked.label,
        layout.mat_size,
        baked.px_per_m,
        car_x=pose.x,
        car_y=pose.y,
        car_yaw=pose.heading,
        cam=cam,
        depth_mm=depth_mm,
    )
    assert np.all(seg_fg[320:360, 280:360] == 0)

    # Plumb-bob distortion preserves label IDs (nearest) and updates YOLO boxes
    coeffs = (-0.18, 0.04, 0.0, 0.0, 0.0)
    seg_dist = apply_plumb_bob_distortion(seg, cam, coeffs, nearest=True)
    assert set(np.unique(seg_dist)).issubset(set(np.unique(seg)) | {0})

    boxes = project_props_to_yolo(layout, car_x=pose.x, car_y=pose.y, car_yaw=pose.heading, cam=cam, traffic_light_state="red")
    dist_boxes = distort_yolo_boxes(boxes, cam, coeffs)
    assert len(dist_boxes) == len(boxes)

    # Fog + noise degradation returns valid uint8 RGB
    rng = np.random.default_rng(7)
    rgb = np.full((cam.height, cam.width, 3), 80, dtype=np.uint8)
    deg = apply_camera_degradation(rgb, rng, noise_std=4.0, fog_density=0.25, depth_m=depth_mm * 0.001, motion_blur_px=3)
    assert deg.shape == rgb.shape and deg.dtype == np.uint8
