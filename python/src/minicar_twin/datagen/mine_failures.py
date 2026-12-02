"""P2-1 (E6 Data Engine): val_holdout failure mining, targeted UE5 synthesis, retraining, and holdout eval."""

from __future__ import annotations

import argparse
from contextlib import nullcontext
import hashlib
import json
import math
from pathlib import Path
import random
import shutil
from typing import Any, Sequence

import numpy as np
from PIL import Image

from minicar_twin.datagen.generate import _plan_frames, annotate_image
from minicar_twin.datagen.projector import (
    CLASS_NAMES,
    CameraIntrinsics,
    YoloBox,
    distort_yolo_boxes,
    project_props_to_yolo,
)
from minicar_twin.datagen.seg_gt import compute_box_occlusion
from minicar_twin.datagen.sensor_effects import apply_camera_degradation, apply_plumb_bob_distortion
from minicar_twin.paths import DATA_DIR, LAYOUTS_DIR, REPO_ROOT, VEHICLES_DIR
from minicar_twin.track import load_layout
from minicar_twin.track.geometry import Pose2D
from minicar_twin.ue_runner import launch_ue_lockstep
from twin_common.lockstep import TwinLockstepClient, unpack_depth_mm

_E6_PLUMB_BOB = (-0.04, 0.01, 0.0, 0.0, 0.0)


def box_iou_xywh(a: Sequence[float], b: Sequence[float]) -> float:
    """Compute IoU between two normalized (xc, yc, w, h) bounding boxes."""
    ax1, ay1 = float(a[0]) - 0.5 * float(a[2]), float(a[1]) - 0.5 * float(a[3])
    ax2, ay2 = float(a[0]) + 0.5 * float(a[2]), float(a[1]) + 0.5 * float(a[3])
    bx1, by1 = float(b[0]) - 0.5 * float(b[2]), float(b[1]) - 0.5 * float(b[3])
    bx2, by2 = float(b[0]) + 0.5 * float(b[2]), float(b[1]) + 0.5 * float(b[3])
    ix1, iy1 = max(ax1, bx1), max(ay1, by1)
    ix2, iy2 = min(ax2, bx2), min(ay2, by2)
    inter = max(0.0, ix2 - ix1) * max(0.0, iy2 - iy1)
    area_a = max(0.0, ax2 - ax1) * max(0.0, ay2 - ay1)
    area_b = max(0.0, bx2 - bx1) * max(0.0, by2 - by1)
    union = area_a + area_b - inter
    return inter / union if union > 1e-12 else 0.0


def match_predictions_to_gt(
    gt_items: Sequence[tuple[int, float, float, float, float]],
    pred_items: Sequence[tuple[int, float, float, float, float, float]],
    *,
    iou_thresh: float = 0.50,
    low_iou_thresh: float = 0.80,
    low_conf_thresh: float = 0.75,
) -> dict[str, Any]:
    """Match YOLO predictions (cls, conf, xc, yc, w, h) against GT boxes and classify edge failures."""
    used_preds: set[int] = set()
    fn_classes: list[str] = []
    fp_classes: list[str] = []
    low_iou_classes: list[str] = []
    low_conf_classes: list[str] = []
    matched_ious: list[float] = []
    min_box_h = min((g[4] for g in gt_items), default=1.0)

    for g_cls, gxc, gyc, gw, gh in gt_items:
        cls_name = CLASS_NAMES[g_cls] if 0 <= g_cls < len(CLASS_NAMES) else str(g_cls)
        best_idx = -1
        best_iou = 0.0
        for p_idx, (p_cls, _conf, pxc, pyc, pw, ph) in enumerate(pred_items):
            if p_idx in used_preds or p_cls != g_cls:
                continue
            iou = box_iou_xywh((gxc, gyc, gw, gh), (pxc, pyc, pw, ph))
            if iou > best_iou:
                best_iou = iou
                best_idx = p_idx
        if best_idx < 0 or best_iou < iou_thresh:
            fn_classes.append(cls_name)
        else:
            used_preds.add(best_idx)
            matched_ious.append(best_iou)
            conf = float(pred_items[best_idx][1])
            if best_iou < low_iou_thresh:
                low_iou_classes.append(cls_name)
            if conf < low_conf_thresh:
                low_conf_classes.append(cls_name)

    for p_idx, (p_cls, _conf, *_rest) in enumerate(pred_items):
        if p_idx not in used_preds:
            cls_name = CLASS_NAMES[p_cls] if 0 <= p_cls < len(CLASS_NAMES) else str(p_cls)
            fp_classes.append(cls_name)

    is_hard = bool(fn_classes or fp_classes or low_iou_classes or low_conf_classes)
    return {
        "fn_classes": fn_classes,
        "fp_classes": fp_classes,
        "low_iou_classes": low_iou_classes,
        "low_conf_classes": low_conf_classes,
        "matched_ious": matched_ious,
        "min_box_h": float(min_box_h),
        "is_hard": is_hard,
    }


def cluster_failure_conditions(records: Sequence[dict[str, Any]]) -> dict[str, Any]:
    """Aggregate hard/failure frame metadata into targeted sampling clusters."""
    hard = [r for r in records if r.get("is_hard")]
    by_class = {c: 0 for c in CLASS_NAMES}
    by_ev = {"dark_high_ev": 0, "mid_ev": 0, "bright_low_ev": 0}
    by_pitch = {"shallow": 0, "mid": 0, "steep": 0}
    by_scale = {"small_far": 0, "mid": 0, "large_near": 0}

    for rec in hard:
        for c in (
            list(rec.get("fn_classes", []))
            + list(rec.get("fp_classes", []))
            + list(rec.get("low_iou_classes", []))
            + list(rec.get("low_conf_classes", []))
        ):
            if c in by_class:
                by_class[c] += 1
        ev = float(rec.get("exposure_ev", 12.5))
        if ev >= 12.8:
            by_ev["dark_high_ev"] += 1
        elif ev <= 12.2:
            by_ev["bright_low_ev"] += 1
        else:
            by_ev["mid_ev"] += 1

        pitch = float(rec.get("cam_pitch_deg", 20.0))
        if pitch <= 19.0:
            by_pitch["shallow"] += 1
        elif pitch >= 21.0:
            by_pitch["steep"] += 1
        else:
            by_pitch["mid"] += 1

        bh = float(rec.get("min_box_h", 0.1))
        if bh < 0.08:
            by_scale["small_far"] += 1
        elif bh > 0.16:
            by_scale["large_near"] += 1
        else:
            by_scale["mid"] += 1

    return {
        "total_frames": len(records),
        "hard_frames": len(hard),
        "fn_count": sum(len(r.get("fn_classes", [])) for r in records),
        "fp_count": sum(len(r.get("fp_classes", [])) for r in records),
        "low_iou_count": sum(len(r.get("low_iou_classes", [])) for r in records),
        "low_conf_count": sum(len(r.get("low_conf_classes", [])) for r in records),
        "by_class": by_class,
        "by_ev": by_ev,
        "by_pitch": by_pitch,
        "by_scale": by_scale,
    }


def plan_targeted_e6_frames(
    cluster_summary: dict[str, Any],
    *,
    count: int = 200,
    seed: int = 606,
) -> list[dict[str, Any]]:
    """Plan targeted synthetic capture frames on `ring` weighted by mined val_holdout failure clusters."""
    rng = random.Random(seed)
    layout = load_layout(LAYOUTS_DIR / "ring.json")
    road = layout.road("main").road
    sig_s = next(p.placement.s for p in layout.props if p.type == "traffic_light")
    stop_s = next(p.placement.s for p in layout.props if p.type == "sign_stop")

    by_class = cluster_summary.get("by_class", {})
    weights = [max(1.0, float(by_class.get(c, 0)) + 1.0) for c in CLASS_NAMES]
    ev_counts = cluster_summary.get("by_ev", {})
    bias_dark = ev_counts.get("dark_high_ev", 0) >= ev_counts.get("bright_low_ev", 0)

    frames: list[dict[str, Any]] = []
    for idx in range(count):
        target_cls = rng.choices(list(CLASS_NAMES), weights=weights, k=1)[0]
        hazard_enabled = False
        hazard_s = 0.0
        light_state = "red" if (idx % 2 == 0) else "green"

        if target_cls in ("traffic_light_red", "traffic_light_green"):
            light_state = "red" if target_cls == "traffic_light_red" else "green"
            # Favor harder far/clipped corners + wide lateral offsets
            s = road.wrap(sig_s - rng.uniform(1.35, 3.05))
            if rng.random() < 0.35:
                hazard_enabled = True
                hazard_s = road.wrap(s + rng.uniform(0.75, 1.45))
        elif target_cls == "sign_stop":
            s = road.wrap(stop_s - rng.uniform(1.00, 2.90))
            if rng.random() < 0.35:
                hazard_enabled = True
                hazard_s = road.wrap(s + rng.uniform(0.80, 1.70))
        else:
            s = rng.uniform(0.0, road.length)
            hazard_enabled = True
            hazard_s = road.wrap(s + rng.uniform(0.65, 2.25))

        exposure_ev = rng.uniform(12.6, 13.5) if (bias_dark and rng.random() < 0.65) else rng.uniform(11.6, 13.4)
        cam_pitch = rng.uniform(16.0, 24.0)
        degrade = (idx % 3 == 0)
        frames.append(
            {
                "layout_id": "ring",
                "style_id": "train_dr" if (idx % 2 == 1) else "default",
                "traffic_light_state": light_state,
                "hazard_enabled": hazard_enabled,
                "hazard_s": hazard_s,
                "start_s": s,
                "lateral_offset_m": rng.uniform(-0.32, -0.06),
                "yaw_offset_rad": rng.uniform(-0.15, 0.15),
                "sun_pitch_deg": rng.uniform(-76.0, -24.0),
                "sun_yaw_deg": rng.uniform(0.0, 360.0),
                "exposure_ev": exposure_ev,
                "cam_pitch_deg": cam_pitch,
                "fog_density": rng.uniform(0.10, 0.24) if degrade else 0.0,
                "noise_std": rng.uniform(3.0, 9.0) if degrade else 0.0,
                "use_plumb_bob": degrade,
            }
        )
    return frames


def _read_gt_txt(lbl_path: Path) -> list[tuple[int, float, float, float, float]]:
    if not lbl_path.exists():
        return []
    out: list[tuple[int, float, float, float, float]] = []
    for line in lbl_path.read_text(encoding="utf-8").splitlines():
        parts = line.strip().split()
        if len(parts) != 5:
            continue
        out.append((int(parts[0]), float(parts[1]), float(parts[2]), float(parts[3]), float(parts[4])))
    return out


def create_degraded_holdout(
    src_dir: Path,
    dst_dir: Path,
    *,
    fog_density: float = 0.22,
    noise_std: float = 8.0,
    seed: int = 909,
) -> Path:
    """Create a deterministic fog + noise + plumb_bob stress copy of final_holdout without modifying final_holdout."""
    cam = CameraIntrinsics.from_vehicle_json(VEHICLES_DIR / "minicar.json")
    rng = np.random.default_rng(seed)
    for sub in ("images/val", "labels/val"):
        (dst_dir / sub).mkdir(parents=True, exist_ok=True)

    for img_path in sorted((src_dir / "images" / "val").glob("*.png")):
        arr = np.asarray(Image.open(img_path).convert("RGB"), dtype=np.uint8)
        warped = apply_plumb_bob_distortion(arr, cam, _E6_PLUMB_BOB)
        degraded = apply_camera_degradation(warped, rng, noise_std=noise_std, fog_density=fog_density)
        Image.fromarray(degraded, mode="RGB").save(dst_dir / "images" / "val" / img_path.name)

        lbl_src = src_dir / "labels" / "val" / f"{img_path.stem}.txt"
        gt = _read_gt_txt(lbl_src)
        boxes = [
            YoloBox(c, CLASS_NAMES[c], xc, yc, w, h, 1.0)
            for (c, xc, yc, w, h) in gt
            if 0 <= c < len(CLASS_NAMES)
        ]
        d_boxes = distort_yolo_boxes(boxes, cam, _E6_PLUMB_BOB)
        txt = "\n".join(b.to_yolo_line() for b in d_boxes)
        (dst_dir / "labels" / "val" / f"{img_path.stem}.txt").write_text(txt + ("\n" if txt else ""), encoding="utf-8")

    yaml_text = (
        f"path: {dst_dir.as_posix()}\n"
        f"train: images/val\n"
        f"val: images/val\n"
        f"nc: {len(CLASS_NAMES)}\n"
        f"names: {list(CLASS_NAMES)}\n"
    )
    (dst_dir / "data.yaml").write_text(yaml_text, encoding="utf-8")
    return dst_dir


def _mine_val_holdout(weights_pt: Path, val_dir: Path, *, device: int | str) -> tuple[dict[str, Any], dict[str, Any]]:
    from ultralytics import YOLO

    model = YOLO(str(weights_pt))
    cam = CameraIntrinsics.from_vehicle_json(VEHICLES_DIR / "minicar.json")
    frame_cfgs = _plan_frames("val_holdout", 300, seed=303)
    img_paths = sorted((val_dir / "images" / "val").glob("*.png"))
    rng = np.random.default_rng(707)

    clean_records: list[dict[str, Any]] = []
    probe_records: list[dict[str, Any]] = []

    for idx, img_path in enumerate(img_paths):
        lbl_path = val_dir / "labels" / "val" / f"{img_path.stem}.txt"
        gt = _read_gt_txt(lbl_path)
        cfg = frame_cfgs[idx] if idx < len(frame_cfgs) else {}
        rgb = np.asarray(Image.open(img_path).convert("RGB"), dtype=np.uint8)

        for is_probe, arr in (
            (False, rgb),
            (True, apply_camera_degradation(apply_plumb_bob_distortion(rgb, cam, _E6_PLUMB_BOB), rng, noise_std=7.0, fog_density=0.20)),
        ):
            res = model.predict(source=arr, imgsz=480, conf=0.25, verbose=False, device=device)
            preds: list[tuple[int, float, float, float, float, float]] = []
            if res and res[0].boxes is not None:
                xywhn = res[0].boxes.xywhn.cpu().numpy()
                cls_ids = res[0].boxes.cls.cpu().numpy().astype(int)
                confs = res[0].boxes.conf.cpu().numpy()
                for c_id, conf, (xc, yc, bw, bh) in zip(cls_ids, confs, xywhn):
                    preds.append((int(c_id), float(conf), float(xc), float(yc), float(bw), float(bh)))
            rec = match_predictions_to_gt(gt, preds)
            rec["frame"] = img_path.name
            rec["exposure_ev"] = float(cfg.get("exposure_ev", 12.5))
            rec["cam_pitch_deg"] = float(cfg.get("cam_pitch_deg", 20.0))
            if is_probe:
                probe_records.append(rec)
            else:
                clean_records.append(rec)

    clean_summary = cluster_failure_conditions(clean_records)
    probe_summary = cluster_failure_conditions(probe_records)
    return clean_summary, probe_summary


def _capture_e6_targeted(
    client: TwinLockstepClient,
    frames: Sequence[dict[str, Any]],
    out_dir: Path,
    *,
    seed: int = 606,
) -> dict[str, Any]:
    base_cam = CameraIntrinsics.from_vehicle_json(VEHICLES_DIR / "minicar.json")
    layout = load_layout(LAYOUTS_DIR / "ring.json")
    road = layout.road("main").road
    rng = np.random.default_rng(seed)

    for sub in ("images/train", "images/val", "labels/train", "labels/val", "samples"):
        (out_dir / sub).mkdir(parents=True, exist_ok=True)

    class_counts = {name: 0 for name in CLASS_NAMES}
    occluded_filtered = 0
    degraded_count = 0
    sha_manifest: dict[str, str] = {}

    for idx, cfg in enumerate(frames):
        client.reset_episode(
            seed=seed + idx,
            layout_id="ring",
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
        obs = client.step_and_observe(0.0, 0.0, num_steps=1, capture_camera=True, capture_depth=True, capture_scan=False)
        arr = np.frombuffer(obs.img_rgb, dtype=np.uint8).reshape(obs.img_height, obs.img_width, 3).copy()
        depth_mm = np.asarray(unpack_depth_mm(obs), dtype=np.uint16).reshape(obs.img_height, obs.img_width) if obs.img_depth_u16 else None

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
        raw_boxes = project_props_to_yolo(
            layout,
            car_x=obs.x,
            car_y=obs.y,
            car_yaw=obs.yaw,
            cam=cam,
            traffic_light_state=obs.traffic_light_state,
            hazard_enabled=cfg["hazard_enabled"],
            hazard_pose=hazard_pose,
        )
        boxes = [
            b
            for b in raw_boxes
            if depth_mm is None or compute_box_occlusion(b, depth_mm, cam) <= 0.75
        ]
        occluded_filtered += len(raw_boxes) - len(boxes)

        if cfg["use_plumb_bob"]:
            arr = apply_plumb_bob_distortion(arr, cam, _E6_PLUMB_BOB)
            boxes = distort_yolo_boxes(boxes, cam, _E6_PLUMB_BOB)
        if cfg["fog_density"] > 0.0 or cfg["noise_std"] > 0.0:
            arr = apply_camera_degradation(arr, rng, noise_std=cfg["noise_std"], fog_density=cfg["fog_density"])
            degraded_count += 1

        for b in boxes:
            class_counts[b.class_name] += 1

        split = "val" if (idx % 7 == 0) else "train"
        stem = f"e6_targeted_{idx:04d}"
        img_path = out_dir / "images" / split / f"{stem}.png"
        lbl_path = out_dir / "labels" / split / f"{stem}.txt"
        img = Image.fromarray(arr, mode="RGB")
        img.save(img_path)
        lbl_txt = "\n".join(b.to_yolo_line() for b in boxes)
        lbl_path.write_text(lbl_txt + ("\n" if lbl_txt else ""), encoding="utf-8")
        sha_manifest[f"images/{split}/{stem}.png"] = hashlib.sha256(img_path.read_bytes()).hexdigest()[:16]

        if idx < 8:
            annotate_image(img, boxes).save(out_dir / "samples" / f"{stem}_ann.png")

    return {
        "frames": len(frames),
        "degraded_frames": degraded_count,
        "occluded_filtered": occluded_filtered,
        "class_counts": class_counts,
        "sha_manifest": sha_manifest,
    }


def _merge_train_dr_and_e6(train_dr_dir: Path, e6_dir: Path, merged_dir: Path) -> dict[str, Any]:
    if merged_dir.exists():
        shutil.rmtree(merged_dir)
    for split in ("train", "val"):
        (merged_dir / "images" / split).mkdir(parents=True, exist_ok=True)
        (merged_dir / "labels" / split).mkdir(parents=True, exist_ok=True)

    counts = {"train": 0, "val": 0}
    hashes: dict[str, str] = {}
    for src in (train_dr_dir, e6_dir):
        for split in ("train", "val"):
            for img_p in sorted((src / "images" / split).glob("*.png")):
                dst_img = merged_dir / "images" / split / img_p.name
                shutil.copy2(img_p, dst_img)
                lbl_p = src / "labels" / split / f"{img_p.stem}.txt"
                if lbl_p.exists():
                    shutil.copy2(lbl_p, merged_dir / "labels" / split / lbl_p.name)
                counts[split] += 1
                hashes[f"images/{split}/{img_p.name}"] = hashlib.sha256(dst_img.read_bytes()).hexdigest()[:16]

    yaml_text = (
        f"path: {merged_dir.as_posix()}\n"
        f"train: images/train\n"
        f"val: images/val\n"
        f"nc: {len(CLASS_NAMES)}\n"
        f"names: {list(CLASS_NAMES)}\n"
    )
    (merged_dir / "data.yaml").write_text(yaml_text, encoding="utf-8")
    return {"counts": counts, "total_frames": counts["train"] + counts["val"], "hashes": hashes}


def _save_e6_chart(before_clean: dict, after_clean: dict, before_deg: dict, after_deg: dict, out_path: Path) -> None:
    out_path.parent.mkdir(parents=True, exist_ok=True)
    labels = ["Clean final_holdout\nmAP@50:95", "Clean\nRecall", "Degraded (Fog+Noise+Lens)\nmAP@50", "Degraded\nmAP@50:95"]
    v_before = [
        before_clean["mAP50_95"]["mean"],
        before_clean["recall"]["mean"],
        before_deg["mAP50"]["mean"],
        before_deg["mAP50_95"]["mean"],
    ]
    v_after = [
        after_clean["mAP50_95"]["mean"],
        after_clean["recall"]["mean"],
        after_deg["mAP50"]["mean"],
        after_deg["mAP50_95"]["mean"],
    ]
    try:
        import matplotlib

        matplotlib.use("Agg")
        import matplotlib.pyplot as plt

        x = np.arange(len(labels))
        w = 0.34
        fig, ax = plt.subplots(figsize=(8.6, 4.6), dpi=140)
        b1 = ax.bar(x - w / 2, v_before, w, label="yolo_dr (600 frames)", color="#6c7a89")
        b2 = ax.bar(x + w / 2, v_after, w, label="yolo_dr_e6 (600 + 200 E6 frames)", color="#1b9e77")
        ax.set_ylabel("3-Seed Mean Score")
        ax.set_title("Phase 2 E6 Data Engine: Untouched Clean & Degraded final_holdout")
        ax.set_xticks(x)
        ax.set_xticklabels(labels)
        ax.set_ylim(0.0, 1.12)
        ax.grid(axis="y", linestyle="--", alpha=0.4)
        ax.legend()
        for bars in (b1, b2):
            for bar in bars:
                h = bar.get_height()
                ax.annotate(f"{h:.4f}", xy=(bar.get_x() + bar.get_width() / 2, h), xytext=(0, 3), textcoords="offset points", ha="center", va="bottom", fontsize=8)
        fig.tight_layout()
        fig.savefig(out_path)
        plt.close(fig)
        return
    except ImportError:
        pass

    from PIL import ImageDraw

    img = Image.new("RGB", (640, 360), (255, 255, 255))
    draw = ImageDraw.Draw(img)
    for i, (vb, va) in enumerate(zip(v_before, v_after)):
        x0 = 60 + i * 140
        draw.rectangle([x0, int(310 - vb * 250), x0 + 40, 310], fill=(108, 122, 137))
        draw.rectangle([x0 + 48, int(310 - va * 250), x0 + 88, 310], fill=(27, 158, 119))
    img.save(out_path)


def main() -> None:
    import torch
    from ultralytics import YOLO
    from minicar_twin.datagen.train_eval import _evaluate, _train_single, aggregate_seed_metrics

    parser = argparse.ArgumentParser(description="Run P2-1 E6 failure-mining Data Engine loop.")
    parser.add_argument("--launch-ue", action="store_true")
    parser.add_argument("--address", default="127.0.0.1:50071")
    parser.add_argument("--port", type=int, default=50071)
    parser.add_argument("--epochs", type=int, default=25)
    parser.add_argument("--e6-count", type=int, default=200)
    parser.add_argument("--seeds", type=int, nargs="+", default=[42, 100, 2026])
    args = parser.parse_args()

    device: int | str = 0 if torch.cuda.is_available() else "cpu"
    datasets_dir = DATA_DIR / "datasets"
    runs_dir = DATA_DIR / "runs"
    out_dir = REPO_ROOT / "results" / "e6"
    out_dir.mkdir(parents=True, exist_ok=True)

    dr_weights = runs_dir / "yolo_dr" / "weights" / "best.pt"
    val_holdout_dir = datasets_dir / "val_holdout"
    final_holdout_dir = datasets_dir / "final_holdout"
    degraded_final_dir = datasets_dir / "final_holdout_degraded"
    e6_only_dir = datasets_dir / "e6_targeted"
    merged_dir = datasets_dir / "train_dr_e6"

    print("[E6 1/5] Mining failures strictly on val_holdout (300 frames)...", flush=True)
    clean_mine, probe_mine = _mine_val_holdout(dr_weights, val_holdout_dir, device=device)
    if torch.cuda.is_available():
        torch.cuda.empty_cache()
    # Combine clean edge cases and probe stress failures for clustering
    cluster_input = probe_mine if clean_mine["hard_frames"] < 10 else clean_mine
    e6_plan = plan_targeted_e6_frames(cluster_input, count=args.e6_count, seed=606)
    mining_report = {
        "val_holdout_clean": clean_mine,
        "val_holdout_degraded_probe": probe_mine,
        "cluster_source": "degraded_probe" if clean_mine["hard_frames"] < 10 else "clean",
        "planned_e6_frames": len(e6_plan),
    }
    (out_dir / "mining_report.json").write_text(json.dumps(mining_report, indent=2), encoding="utf-8")
    print(
        f"  clean hard={clean_mine['hard_frames']}/300, probe hard={probe_mine['hard_frames']}/300 -> planned {len(e6_plan)} targeted frames",
        flush=True,
    )

    print("[E6 2/5] Capturing targeted E6 frames via UE5 Lockstep (RGB + Depth occlusion)...", flush=True)
    ctx = launch_ue_lockstep(port=args.port, log_name="MiniCarE6Datagen.log") if args.launch_ue else nullcontext(args.address)
    with ctx as addr:
        client = TwinLockstepClient(address=addr, timeout=20.0)
        client.wait_until_ready(timeout=60.0)
        cap_meta = _capture_e6_targeted(client, e6_plan, e6_only_dir, seed=606)
    print(f"  captured {cap_meta['frames']} E6 frames ({cap_meta['degraded_frames']} degraded, {cap_meta['occluded_filtered']} occluded filtered)", flush=True)

    print("[E6 3/5] Merging train_dr (600) + e6_targeted (200) & checking zero holdout overlap...", flush=True)
    merged_meta = _merge_train_dr_and_e6(datasets_dir / "train_dr", e6_only_dir, merged_dir)
    if not degraded_final_dir.exists() or not (degraded_final_dir / "data.yaml").exists():
        create_degraded_holdout(final_holdout_dir, degraded_final_dir, fog_density=0.22, noise_std=8.0, seed=909)

    val_hashes = {hashlib.sha256(p.read_bytes()).hexdigest()[:16] for p in sorted((val_holdout_dir / "images" / "val").glob("*.png"))}
    fin_hashes = {hashlib.sha256(p.read_bytes()).hexdigest()[:16] for p in sorted((final_holdout_dir / "images" / "val").glob("*.png"))}
    train_hash_set = set(merged_meta["hashes"].values())
    assert not (train_hash_set & val_hashes), "Holdout leak detected against val_holdout!"
    assert not (train_hash_set & fin_hashes), "Holdout leak detected against final_holdout!"
    (out_dir / "manifest.json").write_text(
        json.dumps(
            {
                "train_dr_e6_counts": merged_meta["counts"],
                "total_frames": merged_meta["total_frames"],
                "e6_capture": {k: v for k, v in cap_meta.items() if k != "sha_manifest"},
                "overlap_with_val_holdout": 0,
                "overlap_with_final_holdout": 0,
            },
            indent=2,
        ),
        encoding="utf-8",
    )

    print("[E6 4/5] Training 3-seed YOLO11n (yolo_dr_e6) on CUDA...", flush=True)
    base_pt = runs_dir / "yolo11n.pt"
    model_init = str(base_pt) if base_pt.exists() else "yolo11n.pt"
    merged_yaml = merged_dir / "data.yaml"
    final_yaml = final_holdout_dir / "data.yaml"
    deg_final_yaml = degraded_final_dir / "data.yaml"

    dr_clean_runs: list[dict] = []
    dr_deg_runs: list[dict] = []
    e6_clean_runs: list[dict] = []
    e6_deg_runs: list[dict] = []

    for seed in args.seeds:
        print(f"  -- seed={seed} --", flush=True)
        dr_seed_pt = runs_dir / f"yolo_dr_s{seed}" / "weights" / "best.pt"
        m_dr = YOLO(str(dr_seed_pt if dr_seed_pt.exists() else dr_weights))
        dr_clean_runs.append(_evaluate(m_dr, final_yaml))
        dr_deg_runs.append(_evaluate(m_dr, deg_final_yaml))

        m_e6, w_e6 = _train_single(model_init, merged_yaml, args.epochs, seed, device, runs_dir, f"yolo_dr_e6_s{seed}")
        e6_clean_runs.append(_evaluate(m_e6, final_yaml))
        e6_deg_runs.append(_evaluate(m_e6, deg_final_yaml))
        if seed == args.seeds[0]:
            canon_dir = runs_dir / "yolo_dr_e6" / "weights"
            canon_dir.mkdir(parents=True, exist_ok=True)
            shutil.copy2(w_e6, canon_dir / "best.pt")

    print("[E6 5/5] Aggregating E6 metrics & saving charts...", flush=True)
    dr_clean_agg = aggregate_seed_metrics(dr_clean_runs)
    dr_deg_agg = aggregate_seed_metrics(dr_deg_runs)
    e6_clean_agg = aggregate_seed_metrics(e6_clean_runs)
    e6_deg_agg = aggregate_seed_metrics(e6_deg_runs)

    payload = {
        "seeds": args.seeds,
        "epochs": args.epochs,
        "train_frames": merged_meta["total_frames"],
        "yolo_dr_final_clean": dr_clean_agg,
        "yolo_dr_e6_final_clean": e6_clean_agg,
        "yolo_dr_final_degraded": dr_deg_agg,
        "yolo_dr_e6_final_degraded": e6_deg_agg,
    }
    (out_dir / "e6_metrics.json").write_text(json.dumps(payload, indent=2), encoding="utf-8")
    _save_e6_chart(dr_clean_agg, e6_clean_agg, dr_deg_agg, e6_deg_agg, REPO_ROOT / "docs" / "images" / "e6_data_engine.png")

    md = [
        "# Phase 2 P2-1: E6 Failure-Mining Data Engine Report",
        "",
        f"- **Mining Split:** `val_holdout` (300 frames; hard frames: `{clean_mine['hard_frames']}` clean, `{probe_mine['hard_frames']}` degraded probe)",
        f"- **Retrained Split:** `train_dr_e6` (`train_dr` 600 + `e6_targeted` {cap_meta['frames']} = {merged_meta['total_frames']} frames; 0 overlap with `val_holdout`/`final_holdout`)",
        f"- **Seeds:** {args.seeds}, `epochs={args.epochs}`",
        "",
        "## Untouched `final_holdout` (Clean & Degraded Stress) 3-Seed Mean ± Std",
        "",
        "| Eval Split | Model | mAP@0.50 | mAP@0.50:0.95 | Precision | Recall |",
        "|---|---|---:|---:|---:|---:|",
        f"| Clean `final_holdout` | `yolo_dr` (600) | {dr_clean_agg['mAP50']['mean']:.4f} ± {dr_clean_agg['mAP50']['std']:.4f} | {dr_clean_agg['mAP50_95']['mean']:.4f} ± {dr_clean_agg['mAP50_95']['std']:.4f} | {dr_clean_agg['precision']['mean']:.4f} | {dr_clean_agg['recall']['mean']:.4f} |",
        f"| Clean `final_holdout` | `yolo_dr_e6` (800) | {e6_clean_agg['mAP50']['mean']:.4f} ± {e6_clean_agg['mAP50']['std']:.4f} | {e6_clean_agg['mAP50_95']['mean']:.4f} ± {e6_clean_agg['mAP50_95']['std']:.4f} | {e6_clean_agg['precision']['mean']:.4f} | {e6_clean_agg['recall']['mean']:.4f} |",
        f"| Degraded `final_holdout` | `yolo_dr` (600) | {dr_deg_agg['mAP50']['mean']:.4f} ± {dr_deg_agg['mAP50']['std']:.4f} | {dr_deg_agg['mAP50_95']['mean']:.4f} ± {dr_deg_agg['mAP50_95']['std']:.4f} | {dr_deg_agg['precision']['mean']:.4f} | {dr_deg_agg['recall']['mean']:.4f} |",
        f"| Degraded `final_holdout` | `yolo_dr_e6` (800) | {e6_deg_agg['mAP50']['mean']:.4f} ± {e6_deg_agg['mAP50']['std']:.4f} | {e6_deg_agg['mAP50_95']['mean']:.4f} ± {e6_deg_agg['mAP50_95']['std']:.4f} | {e6_deg_agg['precision']['mean']:.4f} | {e6_deg_agg['recall']['mean']:.4f} |",
    ]
    (out_dir / "summary.md").write_text("\n".join(md) + "\n", encoding="utf-8")
    print(f"E6 Data Engine complete -> {out_dir / 'summary.md'}", flush=True)


if __name__ == "__main__":
    main()
