"""Exact 3D-to-2D YOLO bounding-box projection matching UE5 TwinCameraModel and TrackBuilder."""

from __future__ import annotations

import json
import math
from dataclasses import dataclass
from pathlib import Path

import numpy as np

from minicar_twin.track.geometry import Pose2D
from minicar_twin.track.schema import Layout

CLASS_NAMES = (
    "traffic_light_red",
    "traffic_light_green",
    "sign_stop",
    "hazard",
)
CLASS_TO_ID = {name: idx for idx, name in enumerate(CLASS_NAMES)}

# Tight local prop bounding boxes (x_min, x_max, y_min, y_max, z_min, z_max) in metres in prop frame
# Matching Source/MiniCarTwin/Private/Track/TrackBuilder.cpp geometry exactly.
PROP_LOCAL_BOXES: dict[str, tuple[float, float, float, float, float, float]] = {
    "traffic_light": (-0.025, 0.045, -0.040, 0.040, 0.345, 0.485),
    "sign_stop": (-0.015, 0.030, -0.088, 0.088, 0.272, 0.448),
    "hazard": (-0.055, 0.055, -0.055, 0.055, 0.000, 0.105),
}


@dataclass(frozen=True)
class CameraIntrinsics:
    width: int
    height: int
    fx: float
    fy: float
    cx: float
    cy: float
    mount_x: float
    mount_y: float
    mount_z: float
    mount_pitch_deg: float

    @classmethod
    def from_vehicle_json(cls, path: Path, cam_pitch_deg: float | None = None) -> CameraIntrinsics:
        data = json.loads(Path(path).read_text(encoding="utf-8"))
        cam = next((c for c in data["cameras"] if c["name"] == "front"), data["cameras"][0])
        return cls(
            width=int(cam["image"]["width"]),
            height=int(cam["image"]["height"]),
            fx=float(cam["intrinsics"]["fx"]),
            fy=float(cam["intrinsics"]["fy"]),
            cx=float(cam["intrinsics"]["cx"]),
            cy=float(cam["intrinsics"]["cy"]),
            mount_x=float(cam["mount"]["x"]),
            mount_y=float(cam["mount"]["y"]),
            mount_z=float(cam["mount"]["z"]),
            mount_pitch_deg=float(cam["mount"]["pitch_deg"] if cam_pitch_deg is None else cam_pitch_deg),
        )


@dataclass(frozen=True)
class YoloBox:
    class_id: int
    class_name: str
    xc: float
    yc: float
    w: float
    h: float
    depth_m: float
    occlusion_ratio: float = 0.0

    def to_yolo_line(self) -> str:
        return f"{self.class_id} {self.xc:.6f} {self.yc:.6f} {self.w:.6f} {self.h:.6f}"

    def to_xyxy_px(self, width: int, height: int) -> tuple[int, int, int, int]:
        x1 = int(round((self.xc - 0.5 * self.w) * width))
        y1 = int(round((self.yc - 0.5 * self.h) * height))
        x2 = int(round((self.xc + 0.5 * self.w) * width))
        y2 = int(round((self.yc + 0.5 * self.h) * height))
        return x1, y1, x2, y2


def prop_world_corners(pose: Pose2D, prop_type: str) -> np.ndarray | None:
    """Return 8x3 (x, y, z) corners in ROS track metres for a prop."""
    bounds = PROP_LOCAL_BOXES.get(prop_type)
    if bounds is None:
        return None
    x0, x1, y0, y1, z0, z1 = bounds
    local = np.array(
        [
            [x, y, z]
            for x in (x0, x1)
            for y in (y0, y1)
            for z in (z0, z1)
        ],
        dtype=np.float64,
    )
    c = math.cos(pose.heading)
    s = math.sin(pose.heading)
    wx = pose.x + local[:, 0] * c - local[:, 1] * s
    wy = pose.y + local[:, 0] * s + local[:, 1] * c
    wz = local[:, 2]
    return np.stack([wx, wy, wz], axis=1)


def project_points(
    points_world: np.ndarray,
    car_x: float,
    car_y: float,
    car_yaw: float,
    cam: CameraIntrinsics,
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Project Nx3 track-frame points into image (u, v, depth_m)."""
    dx = points_world[:, 0] - car_x
    dy = points_world[:, 1] - car_y
    dz = points_world[:, 2]

    cy = math.cos(car_yaw)
    sy = math.sin(car_yaw)
    bx = cy * dx + sy * dy - cam.mount_x
    by = -sy * dx + cy * dy - cam.mount_y
    bz = dz - cam.mount_z

    p = math.radians(cam.mount_pitch_deg)
    cp = math.cos(p)
    sp = math.sin(p)
    cx_ros = cp * bx - sp * bz
    cy_ros = by
    cz_ros = sp * bx + cp * bz

    valid = cx_ros > 0.08
    z_safe = np.where(valid, cx_ros, 1.0)
    u = cam.fx * (-cy_ros / z_safe) + cam.cx
    v = cam.fy * (-cz_ros / z_safe) + cam.cy
    return u, v, cx_ros


def project_props_to_yolo(
    layout: Layout,
    car_x: float,
    car_y: float,
    car_yaw: float,
    cam: CameraIntrinsics,
    traffic_light_state: str = "green",
    hazard_enabled: bool = False,
    hazard_pose: Pose2D | None = None,
    max_range_m: float = 3.8,
    min_box_px: float = 8.0,
    depth_mm: np.ndarray | None = None,
    max_occlusion: float = 0.75,
) -> list[YoloBox]:
    """Project all active visible track props into normalized YOLO bounding boxes."""
    targets: list[tuple[str, Pose2D]] = []
    for prop in layout.props:
        if prop.type == "hazard":
            if hazard_enabled and hazard_pose is None:
                targets.append(("hazard", layout.resolve(prop.placement)))
            continue
        if prop.type not in PROP_LOCAL_BOXES:
            continue
        cls_name = (
            f"traffic_light_{'red' if traffic_light_state.lower() == 'red' else 'green'}"
            if prop.type == "traffic_light"
            else prop.type
        )
        targets.append((cls_name, layout.resolve(prop.placement)))

    if hazard_enabled and hazard_pose is not None:
        targets.append(("hazard", hazard_pose))

    boxes: list[YoloBox] = []
    for cls_name, pose in targets:
        if cls_name not in CLASS_TO_ID:
            continue
        # Only label traffic lights/signs roughly facing the approaching camera (cos angle between prop +X and car->prop vector)
        # Wait: prop +X points AT oncoming traffic, so vector from prop to car has positive dot with prop +X.
        vx = car_x - pose.x
        vy = car_y - pose.y
        dist = math.hypot(vx, vy)
        if dist < 0.25 or dist > max_range_m:
            continue
        if cls_name != "hazard":
            # Prop faces oncoming traffic; back-facing opposite-lane signal/sign isn't intended for this direction
            facing_dot = (vx * math.cos(pose.heading) + vy * math.sin(pose.heading)) / dist
            if facing_dot < 0.20:
                continue

        prop_type = "traffic_light" if cls_name.startswith("traffic_light_") else cls_name
        corners = prop_world_corners(pose, prop_type)
        if corners is None:
            continue
        u, v, depth = project_points(corners, car_x, car_y, car_yaw, cam)
        if np.min(depth) <= 0.15:
            continue

        x1 = float(np.clip(np.min(u), 0.0, cam.width - 1.0))
        x2 = float(np.clip(np.max(u), 0.0, cam.width - 1.0))
        y1 = float(np.clip(np.min(v), 0.0, cam.height - 1.0))
        y2 = float(np.clip(np.max(v), 0.0, cam.height - 1.0))
        bw = x2 - x1
        bh = y2 - y1
        if bw < min_box_px or bh < min_box_px:
            continue

        # Ensure center of bbox lies inside frame
        raw_xc = 0.5 * (float(np.min(u)) + float(np.max(u)))
        raw_yc = 0.5 * (float(np.min(v)) + float(np.max(v)))
        if not (0.0 <= raw_xc <= cam.width and 0.0 <= raw_yc <= cam.height):
            continue

        box = YoloBox(
            class_id=CLASS_TO_ID[cls_name],
            class_name=cls_name,
            xc=((x1 + x2) * 0.5) / cam.width,
            yc=((y1 + y2) * 0.5) / cam.height,
            w=bw / cam.width,
            h=bh / cam.height,
            depth_m=float(np.mean(depth)),
        )
        if depth_mm is not None:
            from minicar_twin.datagen.seg_gt import compute_box_occlusion

            occ = compute_box_occlusion(box, depth_mm, cam)
            if occ > max_occlusion:
                continue
            box = YoloBox(
                class_id=box.class_id,
                class_name=box.class_name,
                xc=box.xc,
                yc=box.yc,
                w=box.w,
                h=box.h,
                depth_m=box.depth_m,
                occlusion_ratio=round(occ, 4),
            )
        boxes.append(box)
    return boxes


def distort_yolo_boxes(
    boxes: list[YoloBox],
    cam: CameraIntrinsics,
    coeffs: tuple[float, ...] | list[float],
) -> list[YoloBox]:
    """Remap pinhole YOLO boxes through OpenCV plumb_bob lens distortion."""
    if not boxes or all(abs(float(c)) < 1e-12 for c in coeffs):
        return list(boxes)

    from minicar_twin.datagen.sensor_effects import distort_pixel_coords

    out: list[YoloBox] = []
    for b in boxes:
        x1, y1, x2, y2 = b.to_xyxy_px(cam.width, cam.height)
        xm = 0.5 * (x1 + x2)
        ym = 0.5 * (y1 + y2)
        pts_u = np.array([x1, xm, x2, x2, x2, xm, x1, x1], dtype=np.float64)
        pts_v = np.array([y1, y1, y1, ym, y2, y2, y2, ym], dtype=np.float64)
        du, dv = distort_pixel_coords(pts_u, pts_v, cam, coeffs)
        nx1 = float(np.clip(np.min(du), 0.0, cam.width - 1.0))
        nx2 = float(np.clip(np.max(du), 0.0, cam.width - 1.0))
        ny1 = float(np.clip(np.min(dv), 0.0, cam.height - 1.0))
        ny2 = float(np.clip(np.max(dv), 0.0, cam.height - 1.0))
        if (nx2 - nx1) < 4.0 or (ny2 - ny1) < 4.0:
            continue
        out.append(
            YoloBox(
                class_id=b.class_id,
                class_name=b.class_name,
                xc=((nx1 + nx2) * 0.5) / cam.width,
                yc=((ny1 + ny2) * 0.5) / cam.height,
                w=(nx2 - nx1) / cam.width,
                h=(ny2 - ny1) / cam.height,
                depth_m=b.depth_m,
                occlusion_ratio=b.occlusion_ratio,
            )
        )
    return out
