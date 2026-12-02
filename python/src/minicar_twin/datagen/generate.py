"""Generate annotated YOLO detection datasets from live UE5 offscreen Lockstep captures."""

from __future__ import annotations

import argparse
import hashlib
import json
import math
import random
from contextlib import nullcontext
from pathlib import Path

import numpy as np
from PIL import Image, ImageDraw

from minicar_twin.datagen.projector import (
    CLASS_NAMES,
    CameraIntrinsics,
    YoloBox,
    project_props_to_yolo,
)
from minicar_twin.paths import DATA_DIR, LAYOUTS_DIR, REPO_ROOT, VEHICLES_DIR
from minicar_twin.track import load_layout
from minicar_twin.track.geometry import Pose2D
from minicar_twin.ue_runner import launch_ue_lockstep
from twin_common.lockstep import TwinLockstepClient

DATASETS_DIR = DATA_DIR / "datasets"

BOX_COLORS = {
    "traffic_light_red": (255, 64, 64),
    "traffic_light_green": (50, 230, 90),
    "sign_stop": (255, 165, 40),
    "hazard": (255, 220, 40),
}


def annotate_image(img: Image.Image, boxes: list[YoloBox]) -> Image.Image:
    out = img.copy()
    draw = ImageDraw.Draw(out)
    w, h = out.size
    for b in boxes:
        x1, y1, x2, y2 = b.to_xyxy_px(w, h)
        color = BOX_COLORS.get(b.class_name, (255, 255, 255))
        draw.rectangle([x1, y1, x2, y2], outline=color, width=2)
        draw.text((x1 + 2, max(0, y1 - 12)), f"{b.class_name} ({b.depth_m:.2f}m)", fill=color)
    return out


def _plan_frames(
    spec_name: str,
    count: int,
    seed: int,
) -> list[dict]:
    rng = random.Random(seed)
    is_holdout = spec_name == "holdout_eval"
    is_dr = spec_name == "train_dr"
    layout_id = "chicane" if is_holdout else "ring"
    layout = load_layout(LAYOUTS_DIR / f"{layout_id}.json")
    road = layout.road("main").road

    # Locate key props along the road so all 4 target classes are well balanced
    sig_s = next(p.placement.s for p in layout.props if p.type == "traffic_light")
    stop_s = next(p.placement.s for p in layout.props if p.type == "sign_stop")

    frames: list[dict] = []
    for idx in range(count):
        bucket = idx % 4
        hazard_enabled = False
        hazard_s = 0.0
        # Balance red vs green evenly within every bucket (including bucket == 0)
        light_state = "red" if ((idx // 4) % 2 == 0) else "green"

        if bucket == 0:
            # Approach traffic light along the straight before the signal
            min_back = 1.15 if layout_id == "chicane" else 1.05
            max_back = min(2.85, sig_s - 0.05) if sig_s > 1.80 else min(1.48, sig_s - 0.02)
            s = road.wrap(sig_s - rng.uniform(min_back, max(min_back + 0.10, max_back)))
        elif bucket == 1:
            # Approach stop sign (0.65..2.80 m before sign)
            max_back = min(2.80, stop_s - 0.10) if layout_id == "ring" else 1.65
            s = road.wrap(stop_s - rng.uniform(0.65, max(0.95, max_back)))
            if rng.random() < 0.35:
                hazard_enabled = True
                hazard_s = road.wrap(s + rng.uniform(0.80, 1.80))
        elif bucket == 2:
            # Hazard obstacle anywhere along the loop
            s = rng.uniform(0.0, road.length)
            hazard_enabled = True
            hazard_s = road.wrap(s + rng.uniform(0.70, 2.10))
        else:
            # Diverse curve / straight viewpoint (sometimes with hazard, sometimes empty background)
            s = rng.uniform(0.0, road.length)
            if rng.random() < 0.45:
                hazard_enabled = True
                hazard_s = road.wrap(s + rng.uniform(0.75, 2.30))

        if is_dr:
            style_id = "train_dr" if (idx % 2 == 1) else "default"
            sun_pitch = rng.uniform(-75.0, -25.0)
            sun_yaw = rng.uniform(0.0, 360.0)
            exposure_ev = rng.uniform(11.6, 13.4)
            cam_pitch = rng.uniform(16.5, 23.5)
            lat = rng.uniform(-0.30, -0.08)
            yaw_off = rng.uniform(-0.14, 0.14)
        elif is_holdout:
            style_id = "holdout"
            sun_pitch = rng.uniform(-68.0, -32.0)
            sun_yaw = rng.uniform(0.0, 360.0)
            exposure_ev = rng.uniform(11.9, 13.1)
            cam_pitch = rng.uniform(17.5, 22.5)
            lat = rng.uniform(-0.26, -0.14)
            yaw_off = rng.uniform(-0.10, 0.10)
        else:
            style_id = "default"
            sun_pitch = -50.0
            sun_yaw = 35.0
            exposure_ev = 12.5
            cam_pitch = 20.0
            lat = rng.uniform(-0.26, -0.14)
            yaw_off = rng.uniform(-0.08, 0.08)

        frames.append(
            {
                "layout_id": layout_id,
                "style_id": style_id,
                "traffic_light_state": light_state,
                "hazard_enabled": hazard_enabled,
                "hazard_s": hazard_s,
                "start_s": s,
                "lateral_offset_m": lat,
                "yaw_offset_rad": yaw_off,
                "sun_pitch_deg": sun_pitch,
                "sun_yaw_deg": sun_yaw,
                "exposure_ev": exposure_ev,
                "cam_pitch_deg": cam_pitch,
            }
        )
    return frames


def capture_dataset(
    client: TwinLockstepClient,
    spec_name: str,
    count: int,
    seed: int,
    out_dir: Path,
    sample_count: int = 8,
) -> dict:
    base_cam = CameraIntrinsics.from_vehicle_json(VEHICLES_DIR / "minicar.json")
    frames = _plan_frames(spec_name, count, seed)
    layouts = {
        "ring": load_layout(LAYOUTS_DIR / "ring.json"),
        "chicane": load_layout(LAYOUTS_DIR / "chicane.json"),
    }

    for sub in ("images/train", "images/val", "labels/train", "labels/val", "samples"):
        (out_dir / sub).mkdir(parents=True, exist_ok=True)

    is_holdout = spec_name == "holdout_eval"
    class_counts = {name: 0 for name in CLASS_NAMES}
    sha_manifest: dict[str, str] = {}
    rgb_stats = {"min_mean": 255.0, "max_mean": 0.0}

    for idx, cfg in enumerate(frames):
        obs = client.reset_episode(
            seed=seed + idx,
            layout_id=cfg["layout_id"],
            style_id=cfg["style_id"],
            traffic_light_state=cfg["traffic_light_state"],
            hazard_enabled=cfg["hazard_enabled"],
            hazard_s=cfg["hazard_s"],
            start_s=cfg["start_s"],
            lateral_offset_m=cfg["lateral_offset_m"],
            yaw_offset_rad=cfg["yaw_offset_rad"],
            dr_sun_pitch_deg=cfg["sun_pitch_deg"],
            dr_sun_yaw_deg=cfg["sun_yaw_deg"],
            dr_exposure_ev=cfg["exposure_ev"],
            dr_cam_pitch_deg=cfg["cam_pitch_deg"],
        )
        if obs.status != "ok" or obs.img_width <= 0 or not obs.img_rgb:
            raise RuntimeError(f"{spec_name}[{idx}] failed: status={obs.status}, w={obs.img_width}, bytes={len(obs.img_rgb)}")

        arr = np.frombuffer(obs.img_rgb, dtype=np.uint8).reshape(obs.img_height, obs.img_width, 3)
        mean_luma = float(arr.mean())
        rgb_stats["min_mean"] = min(rgb_stats["min_mean"], mean_luma)
        rgb_stats["max_mean"] = max(rgb_stats["max_mean"], mean_luma)

        layout = layouts[cfg["layout_id"]]
        road = layout.road("main").road
        hazard_pose: Pose2D | None = None
        if cfg["hazard_enabled"]:
            hp = road.pose_at(road.wrap(cfg["hazard_s"])).offset(-0.20)
            hazard_pose = Pose2D(hp.x, hp.y, hp.heading + math.pi)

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
        boxes = project_props_to_yolo(
            layout,
            car_x=obs.x,
            car_y=obs.y,
            car_yaw=obs.yaw,
            cam=cam,
            traffic_light_state=obs.traffic_light_state,
            hazard_enabled=cfg["hazard_enabled"],
            hazard_pose=hazard_pose,
        )
        for b in boxes:
            class_counts[b.class_name] += 1

        split = "val" if (is_holdout or (idx % 7 == 0)) else "train"
        stem = f"{spec_name}_{idx:04d}"
        img_path = out_dir / "images" / split / f"{stem}.png"
        lbl_path = out_dir / "labels" / split / f"{stem}.txt"

        img = Image.fromarray(arr, mode="RGB")
        img.save(img_path)
        lbl_text = "\n".join(b.to_yolo_line() for b in boxes)
        lbl_path.write_text(lbl_text + ("\n" if lbl_text else ""), encoding="utf-8")

        sha_manifest[f"images/{split}/{stem}.png"] = hashlib.sha256(img_path.read_bytes()).hexdigest()[:16]

        if idx < sample_count or (boxes and idx % max(1, count // sample_count) == 0 and len(list((out_dir / "samples").glob("*.png"))) < sample_count):
            ann = annotate_image(img, boxes)
            ann.save(out_dir / "samples" / f"{stem}_ann.png")

    yaml_text = (
        f"path: {out_dir.as_posix()}\n"
        f"train: {'images/val' if is_holdout else 'images/train'}\n"
        f"val: images/val\n"
        f"nc: {len(CLASS_NAMES)}\n"
        f"names: {list(CLASS_NAMES)}\n"
    )
    (out_dir / "data.yaml").write_text(yaml_text, encoding="utf-8")

    summary = {
        "dataset": spec_name,
        "frames": count,
        "seed": seed,
        "class_counts": class_counts,
        "rgb_mean_luma_range": [round(rgb_stats["min_mean"], 2), round(rgb_stats["max_mean"], 2)],
        "image_sha256_prefix": sha_manifest,
    }
    return summary


def main() -> None:
    parser = argparse.ArgumentParser(description="Capture MiniCarTwin synthetic YOLO datasets via Lockstep gRPC.")
    parser.add_argument("--address", default="127.0.0.1:50071")
    parser.add_argument("--launch-ue", action="store_true", help="Launch and terminate UE5 offscreen automatically")
    parser.add_argument("--port", type=int, default=50071)
    parser.add_argument("--smoke", action="store_true", help="Capture 8 smoke frames for visual verification")
    parser.add_argument("--base-count", type=int, default=240)
    parser.add_argument("--dr-count", type=int, default=340)
    parser.add_argument("--holdout-count", type=int, default=120)
    args = parser.parse_args()

    ctx = launch_ue_lockstep(port=args.port, log_name="MiniCarDatagen.log") if args.launch_ue else nullcontext(args.address)
    with ctx as addr:
        client = TwinLockstepClient(address=addr, timeout=20.0)
        client.wait_until_ready(timeout=60.0)

        if args.smoke:
            s1 = capture_dataset(client, "train_base", 4, 101, DATASETS_DIR / "smoke_ring", sample_count=4)
            s2 = capture_dataset(client, "holdout_eval", 4, 303, DATASETS_DIR / "smoke_chicane", sample_count=4)
            print(json.dumps({"smoke_ring": s1["rgb_mean_luma_range"], "smoke_chicane": s2["rgb_mean_luma_range"], "ring_classes": s1["class_counts"], "chicane_classes": s2["class_counts"]}, indent=2))
            return

        manifest = {
            "train_base": capture_dataset(client, "train_base", args.base_count, 101, DATASETS_DIR / "train_base"),
            "train_dr": capture_dataset(client, "train_dr", args.dr_count, 202, DATASETS_DIR / "train_dr"),
            "holdout_eval": capture_dataset(client, "holdout_eval", args.holdout_count, 303, DATASETS_DIR / "holdout_eval"),
        }
        manifest_dir = REPO_ROOT / "results" / "datagen"
        manifest_dir.mkdir(parents=True, exist_ok=True)
        compact = {}
        for k, v in manifest.items():
            all_hashes = "".join(sorted(v["image_sha256_prefix"].values())).encode()
            compact[k] = {
                "frames": v["frames"],
                "seed": v["seed"],
                "class_counts": v["class_counts"],
                "rgb_mean_luma_range": v["rgb_mean_luma_range"],
                "dataset_sha256": hashlib.sha256(all_hashes).hexdigest(),
            }
        (manifest_dir / "manifest.json").write_text(json.dumps(compact, indent=2), encoding="utf-8")
        print(json.dumps(compact, indent=2))


if __name__ == "__main__":
    main()
