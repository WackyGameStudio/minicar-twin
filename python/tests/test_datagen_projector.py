"""Unit tests for 3D-to-2D prop projection and YOLO box generation."""

from pathlib import Path

from minicar_twin.datagen.projector import (
    CLASS_NAMES,
    CameraIntrinsics,
    project_props_to_yolo,
)
from minicar_twin.paths import LAYOUTS_DIR, VEHICLES_DIR
from minicar_twin.track import load_layout


def test_projector_sees_south_signal_on_ring():
    layout = load_layout(LAYOUTS_DIR / "ring.json")
    cam = CameraIntrinsics.from_vehicle_json(VEHICLES_DIR / "minicar.json")
    road = layout.road("main").road
    # Car at s = 0.30 m in right lane, facing signal_south at s = 2.20 m (~1.9 m ahead)
    pose = road.pose_at(0.30).offset(-0.20)
    boxes = project_props_to_yolo(
        layout,
        car_x=pose.x,
        car_y=pose.y,
        car_yaw=pose.heading,
        cam=cam,
        traffic_light_state="red",
    )
    assert len(boxes) == 1
    assert boxes[0].class_name == "traffic_light_red"
    assert 0.5 < boxes[0].xc < 0.95
    assert 0.05 < boxes[0].yc < 0.5


def test_projector_sees_stop_sign_and_hazard():
    layout = load_layout(LAYOUTS_DIR / "ring.json")
    cam = CameraIntrinsics.from_vehicle_json(VEHICLES_DIR / "minicar.json")
    road = layout.road("main").road
    pose = road.pose_at(9.80).offset(-0.20)
    haz_pose = road.pose_at(10.60).offset(-0.20)
    boxes = project_props_to_yolo(
        layout,
        car_x=pose.x,
        car_y=pose.y,
        car_yaw=pose.heading,
        cam=cam,
        traffic_light_state="green",
        hazard_enabled=True,
        hazard_pose=haz_pose,
    )
    names = {b.class_name for b in boxes}
    assert "sign_stop" in names
    assert "hazard" in names
    for b in boxes:
        assert 0.0 <= b.xc <= 1.0
        assert 0.0 <= b.yc <= 1.0
        assert 0.0 < b.w <= 1.0
        assert 0.0 < b.h <= 1.0
        assert b.class_name in CLASS_NAMES
