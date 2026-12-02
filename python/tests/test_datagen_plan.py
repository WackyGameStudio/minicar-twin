"""Unit tests for balanced datagen planning and multi-seed metric aggregation."""

import math

from minicar_twin.datagen.generate import _plan_frames
from minicar_twin.datagen.projector import CLASS_NAMES, CameraIntrinsics, project_props_to_yolo
from minicar_twin.datagen.train_eval import aggregate_seed_metrics
from minicar_twin.paths import LAYOUTS_DIR, VEHICLES_DIR
from minicar_twin.track import load_layout
from minicar_twin.track.geometry import Pose2D


def test_plan_frames_splits_and_class_balance():
    base = _plan_frames("train_base", 600, 101)
    dr = _plan_frames("train_dr", 600, 202)
    val_ho = _plan_frames("val_holdout", 300, 303)
    fin_ho = _plan_frames("final_holdout", 300, 404)

    assert len(base) == len(dr) == 600
    assert len(val_ho) == len(fin_ho) == 300
    assert all(f["layout_id"] == "ring" and f["style_id"] == "default" for f in base)
    assert all(f["layout_id"] == "ring" and f["style_id"] in ("default", "train_dr") for f in dr)
    assert all(f["layout_id"] == "chicane" and f["style_id"] == "holdout" for f in val_ho)
    assert all(f["layout_id"] == "chicane" and f["style_id"] == "holdout" for f in fin_ho)
    assert [f["start_s"] for f in val_ho[:10]] != [f["start_s"] for f in fin_ho[:10]]

    # Verify analytical projection yields >= 60 instances for every class on 300-frame holdout
    layout = load_layout(LAYOUTS_DIR / "chicane.json")
    road = layout.road("main").road
    base_cam = CameraIntrinsics.from_vehicle_json(VEHICLES_DIR / "minicar.json")
    counts = {c: 0 for c in CLASS_NAMES}
    for cfg in fin_ho:
        pose = road.pose_at(cfg["start_s"]).offset(cfg["lateral_offset_m"])
        car_yaw = pose.heading + cfg["yaw_offset_rad"]
        haz_pose = None
        if cfg["hazard_enabled"]:
            hp = road.pose_at(road.wrap(cfg["hazard_s"])).offset(-0.20)
            haz_pose = Pose2D(hp.x, hp.y, hp.heading + math.pi)
        cam = CameraIntrinsics(
            width=base_cam.width,
            height=base_cam.height,
            fx=base_cam.fx,
            fy=base_cam.fy,
            cx=base_cam.cx,
            cy=base_cam.cy,
            mount_x=base_cam.mount_x,
            mount_y=base_cam.mount_y,
            mount_z=base_cam.mount_z,
            mount_pitch_deg=cfg["cam_pitch_deg"],
        )
        for b in project_props_to_yolo(
            layout,
            car_x=pose.x,
            car_y=pose.y,
            car_yaw=car_yaw,
            cam=cam,
            traffic_light_state=cfg["traffic_light_state"],
            hazard_enabled=cfg["hazard_enabled"],
            hazard_pose=haz_pose,
        ):
            counts[b.class_name] += 1

    for cls_name, n in counts.items():
        assert n >= 60, f"{cls_name} only had {n} instances in 300-frame final_holdout"


def test_aggregate_seed_metrics_mean_and_std():
    runs = [
        {
            "mAP50": 0.90,
            "mAP50_95": 0.80,
            "precision": 0.92,
            "recall": 0.88,
            "inference_ms": 2.0,
            "per_class_ap50": {c: 0.90 for c in CLASS_NAMES},
        },
        {
            "mAP50": 0.94,
            "mAP50_95": 0.84,
            "precision": 0.96,
            "recall": 0.92,
            "inference_ms": 2.4,
            "per_class_ap50": {c: 0.94 for c in CLASS_NAMES},
        },
    ]
    agg = aggregate_seed_metrics(runs)
    assert agg["mAP50"] == {"mean": 0.92, "std": 0.02}
    assert agg["mAP50_95"] == {"mean": 0.82, "std": 0.02}
    assert agg["per_class_ap50"]["hazard"] == {"mean": 0.92, "std": 0.02}
