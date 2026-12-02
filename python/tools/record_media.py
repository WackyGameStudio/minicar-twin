"""Record v2.5 UE5 Lockstep multimodal sensor figure, GIFs, and H.264 demo MP4 for MiniCarTwin."""

from __future__ import annotations

import argparse
import json
import math
import subprocess
import tempfile
from pathlib import Path
from typing import Any

import imageio_ffmpeg
import numpy as np
from PIL import Image, ImageDraw, ImageFont

from minicar_twin.datagen.projector import CameraIntrinsics
from minicar_twin.datagen.seg_gt import project_mat_labels_to_camera
from minicar_twin.drive.agent import MiniCarPerceptionAgent
from minicar_twin.drive.run_e4 import DEFAULT_WEIGHTS, SCENARIOS, make_yolo_detector, render_overlay
from minicar_twin.infer.onnx_runtime import OnnxYoloDetector
from minicar_twin.paths import BAKED_TRACKS_DIR, DATA_DIR, REPO_ROOT, VEHICLES_DIR
from minicar_twin.track.bake import label_preview
from minicar_twin.ue_runner import launch_ue_lockstep
from minicar_twin.vv.scenarios import ScenarioSpec, build_vv_scenarios
from twin_common.lockstep import LockstepObs, TwinLockstepClient, unpack_depth_mm, unpack_scan_ranges

DEFAULT_ONNX_YOLO = DATA_DIR / "models" / "yolo11n_minicar.onnx"


def _load_font(size: int = 16) -> ImageFont.ImageFont:
    for cand in ("consola.ttf", "arial.ttf", "DejaVuSansMono.ttf"):
        try:
            return ImageFont.truetype(cand, size=size)
        except OSError:
            continue
    return ImageFont.load_default()


def _parse_metrics(metrics_json: str) -> dict[str, Any]:
    if not metrics_json:
        return {}
    try:
        parsed = json.loads(metrics_json)
        return parsed if isinstance(parsed, dict) else {}
    except json.JSONDecodeError:
        return {}


def _build_detector(weights: Path) -> Any:
    if weights.suffix.lower() == ".onnx" and weights.exists():
        print(f"Using ONNX Runtime detector: {weights}")
        return OnnxYoloDetector(weights)
    if DEFAULT_ONNX_YOLO.exists() and weights == DEFAULT_ONNX_YOLO:
        return OnnxYoloDetector(DEFAULT_ONNX_YOLO)
    print(f"Using PyTorch YOLO detector: {weights}")
    return make_yolo_detector(weights)


def _render_lidar_radar(
    scan_ranges: tuple[float, ...] | list[float] | None,
    size: tuple[int, int] = (240, 240),
    max_range_m: float = 4.0,
) -> Image.Image:
    w, h = size
    im = Image.new("RGB", (w, h), (12, 18, 26))
    draw = ImageDraw.Draw(im)
    cx = w // 2
    cy = int(h * 0.68)
    radius_px = min(w, h) * 0.44

    # Concentric range rings (1m, 2m, 3m, 4m)
    for rm in (1.0, 2.0, 3.0, 4.0):
        rp = int(round(radius_px * (rm / max_range_m)))
        draw.ellipse([cx - rp, cy - rp, cx + rp, cy + rp], outline=(38, 54, 72), width=1)
        draw.text((cx + 3, cy - rp + 2), f"{int(rm)}m", fill=(105, 130, 155))

    # Crosshair & +/-135 deg FOV cone
    draw.line([(cx, cy - int(radius_px)), (cx, cy + int(radius_px * 0.55))], fill=(30, 44, 60), width=1)
    draw.line([(cx - int(radius_px), cy), (cx + int(radius_px), cy)], fill=(30, 44, 60), width=1)

    if scan_ranges:
        n = len(scan_ranges)
        angles = np.linspace(math.radians(-135.0), math.radians(135.0), n)
        pts: list[tuple[int, int]] = []
        for ang, r in zip(angles, scan_ranges):
            if r <= 0.02 or r > max_range_m + 0.5:
                continue
            rc = min(float(r), max_range_m)
            # Vehicle forward = +X -> screen up (-y); vehicle left = +Y -> screen left (-x)
            px = int(round(cx - (rc / max_range_m) * radius_px * math.sin(ang)))
            py = int(round(cy - (rc / max_range_m) * radius_px * math.cos(ang)))
            pts.append((px, py))
            if r < 0.85:
                col = (255, 75, 75)
            elif r < 1.8:
                col = (255, 195, 55)
            else:
                col = (60, 235, 145)
            draw.ellipse([px - 2, py - 2, px + 2, py + 2], fill=col)

    # Ego vehicle triangle
    draw.polygon([(cx, cy - 10), (cx - 6, cy + 7), (cx + 6, cy + 7)], fill=(70, 195, 255), outline=(235, 248, 255))
    draw.rectangle([0, 0, w, 20], fill=(18, 26, 38))
    draw.text((8, 4), "TwinScan2D LiDAR (181 rays)", fill=(190, 225, 250))
    return im


def _colorize_depth(depth_mm: np.ndarray, max_m: float = 4.5) -> Image.Image:
    dm = depth_mm.astype(np.float32) * 0.001
    valid = dm > 0.02
    norm = np.clip(1.0 - dm / max_m, 0.0, 1.0)
    # Near=warm orange/yellow -> mid=cyan -> far=deep navy
    r = np.where(valid, np.clip(255.0 * (norm ** 1.4) * 1.35, 0, 255), 14)
    g = np.where(valid, np.clip(255.0 * np.sin(norm * math.pi), 0, 255), 18)
    b = np.where(valid, np.clip(255.0 * ((1.0 - norm) ** 0.7) * 0.9 + 40.0, 0, 255), 26)
    rgb = np.stack([r, g, b], axis=-1).astype(np.uint8)
    return Image.fromarray(rgb, mode="RGB")


def _panel_with_header(img: Image.Image, title: str, target_size: tuple[int, int] = (640, 480)) -> Image.Image:
    w, h = target_size
    panel = img.resize((w, h), Image.Resampling.BILINEAR).convert("RGB")
    draw = ImageDraw.Draw(panel)
    draw.rectangle([0, 0, w, 30], fill=(14, 20, 30))
    draw.text((12, 8), title, fill=(235, 245, 255))
    return panel


def _generate_multimodal_figure(client: TwinLockstepClient, agent: MiniCarPerceptionAgent, out_path: Path) -> None:
    """Capture RGB+YOLO, Depth, 2D LiDAR, and analytical Lane Seg GT in one 2x2 figure."""
    baked_dir = BAKED_TRACKS_DIR / "chicane" / "holdout"
    mat_label = np.asarray(Image.open(baked_dir / "mat_label.png"), dtype=np.uint8)
    bake_meta = json.loads((baked_dir / "bake.json").read_text(encoding="utf-8"))
    mat_size_m = tuple(float(x) for x in bake_meta["mat"]["size_m"])
    px_per_m = int(bake_meta["mat"]["px_per_m"])
    cam = CameraIntrinsics.from_vehicle_json(VEHICLES_DIR / "minicar.json", cam_pitch_deg=20.0)

    # Dynamic lead vehicle slightly ahead on unseen chicane/holdout near crosswalk/sign
    vv_map = {s.scenario_id: s for s in build_vv_scenarios()}
    lead_spec = next(s for s in vv_map.values() if s.track == "chicane" and s.category == "lead_brake")

    agent.reset()
    obs = client.reset_episode(
        seed=lead_spec.seed,
        layout_id=lead_spec.track,
        style_id=lead_spec.style,
        traffic_light_state="red",
        hazard_enabled=True,
        hazard_s=2.0,
        start_s=0.35,
        lateral_offset_m=-0.20,
        dr_sun_pitch_deg=-48.0,
        dr_exposure_ev=12.5,
        scenario_json=lead_spec.to_ue_scenario_json(),
    )

    # Advance a few steps so car faces lead_vehicle / hazard cleanly, requesting depth + scan
    for step_idx in range(18):
        rgb = np.frombuffer(obs.img_rgb, dtype=np.uint8).reshape(obs.img_height, obs.img_width, 3)
        scan = unpack_scan_ranges(obs) if obs.scan_count > 0 else None
        dec = agent.step(rgb, dt=0.05, scan_ranges=scan)
        obs = client.step_and_observe(
            speed_mps=dec.speed_mps,
            steer_rad=dec.steer_rad,
            num_steps=10,
            capture_camera=True,
            capture_depth=(step_idx >= 16),
            capture_scan=True,
        )

    rgb = np.frombuffer(obs.img_rgb, dtype=np.uint8).reshape(obs.img_height, obs.img_width, 3)
    scan = unpack_scan_ranges(obs)
    dec = agent.step(rgb, dt=0.05, scan_ranges=scan)

    depth_u16 = np.array(unpack_depth_mm(obs), dtype=np.uint16).reshape(obs.img_height, obs.img_width)
    seg = project_mat_labels_to_camera(
        mat_label,
        mat_size_m,
        px_per_m,
        car_x=obs.x,
        car_y=obs.y,
        car_yaw=obs.yaw,
        cam=cam,
        depth_mm=depth_u16,
    )
    seg_vis = Image.fromarray(label_preview(seg), mode="RGB")

    p1 = _panel_with_header(render_overlay(rgb, dec, "chicane/holdout"), "1) Front RGB + ONNX YOLO11n + BEV Lane Target")
    p2 = _panel_with_header(_colorize_depth(depth_u16), "2) SCS_SceneDepth (uint16 mm) Readback")
    p3 = _panel_with_header(_render_lidar_radar(scan, size=(640, 480)), "3) TwinScan2D 2D LiDAR (181 rays, -135..+135 deg)")
    p4 = _panel_with_header(seg_vis, "4) MatLabel Camera Segmentation GT (Depth Occluded)")

    canvas = Image.new("RGB", (1280, 960), (10, 14, 20))
    canvas.paste(p1, (0, 0))
    canvas.paste(p2, (640, 0))
    canvas.paste(p3, (0, 480))
    canvas.paste(p4, (640, 480))
    out_path.parent.mkdir(parents=True, exist_ok=True)
    canvas.save(out_path, format="PNG", optimize=True)
    print(f"Saved multimodal snapshot {out_path.name}: {out_path.stat().st_size / 1024:.1f} KB")


def _record_e4_episode(
    client: TwinLockstepClient,
    agent: MiniCarPerceptionAgent,
    spec: dict,
    *,
    max_time_s: float,
    tag: str,
    dt_step: float = 0.05,
    num_substeps: int = 10,
) -> list[Image.Image]:
    agent.reset()
    obs: LockstepObs = client.reset_episode(
        seed=spec["seed"],
        layout_id=spec["layout_id"],
        style_id=spec["style_id"],
        traffic_light_state=spec["traffic_light_state"],
        hazard_enabled=spec["hazard_enabled"],
        hazard_s=spec["hazard_s"],
        start_s=spec["start_s"],
        lateral_offset_m=spec["lateral_offset_m"],
        dr_sun_pitch_deg=spec.get("sun_pitch_deg", -50.0),
        dr_sun_yaw_deg=spec.get("sun_yaw_deg", 35.0),
        dr_exposure_ev=spec.get("exposure_ev", 12.5),
        dr_cam_pitch_deg=spec.get("cam_pitch_deg", 20.0),
    )

    frames: list[Image.Image] = []
    max_steps = int(round(max_time_s / dt_step))
    for _ in range(max_steps):
        rgb = np.frombuffer(obs.img_rgb, dtype=np.uint8).reshape(obs.img_height, obs.img_width, 3)
        decision = agent.step(rgb, dt_step)
        frames.append(render_overlay(rgb, decision, f"{tag} t={obs.sim_time:4.1f}s"))

        obs = client.step_and_observe(
            speed_mps=decision.speed_mps,
            steer_rad=decision.steer_rad,
            num_steps=num_substeps,
            capture_camera=True,
        )
        if obs.off_track or obs.collision:
            break
        if spec["goal"] == "lap" and tag.startswith("chicane") and obs.lap_count >= 1:
            break
    return frames


def _record_vv_clip(
    client: TwinLockstepClient,
    agent: MiniCarPerceptionAgent,
    spec: ScenarioSpec,
    *,
    max_steps: int,
    label: str,
) -> list[Image.Image]:
    agent.reset()
    obs = client.reset_episode(
        seed=spec.seed,
        layout_id=spec.track,
        style_id=spec.style,
        traffic_light_state="green",
        hazard_enabled=False,
        hazard_s=0.0,
        start_s=spec.start_s,
        lateral_offset_m=-0.20,
        dr_sun_pitch_deg=spec.sun_pitch_deg,
        dr_exposure_ev=spec.exposure_ev,
        scenario_json=spec.to_ue_scenario_json(),
    )

    frames: list[Image.Image] = []
    for _ in range(max_steps):
        rgb = np.frombuffer(obs.img_rgb, dtype=np.uint8).reshape(obs.img_height, obs.img_width, 3)
        scan = unpack_scan_ranges(obs) if obs.scan_count > 0 else None
        dec = agent.step(rgb, dt=0.05, scan_ranges=scan)
        m = _parse_metrics(obs.metrics_json)
        ds = float(m.get("driving_score", 1.0))
        clr = float(m.get("min_clearance_m", 9.9))

        cam_panel = render_overlay(rgb, dec, f"{label} t={obs.sim_time:4.1f}s").resize((560, 320), Image.Resampling.BILINEAR)
        radar_panel = _render_lidar_radar(scan, size=(240, 320), max_range_m=4.0)
        d = ImageDraw.Draw(radar_panel)
        d.rectangle([0, 290, 240, 320], fill=(18, 26, 38))
        d.text((8, 298), f"Score={ds:.2f} MinClr={min(clr, 9.9):.2f}m", fill=(120, 240, 175))

        frame = Image.new("RGB", (800, 320), (14, 18, 24))
        frame.paste(cam_panel, (0, 0))
        frame.paste(radar_panel, (560, 0))
        frames.append(frame)

        obs = client.step_and_observe(
            speed_mps=dec.speed_mps,
            steer_rad=dec.steer_rad,
            num_steps=10,
            capture_camera=True,
            capture_scan=True,
        )
        route_comp = float(_parse_metrics(obs.metrics_json).get("route_completion", 0.0))
        if obs.off_track or obs.collision or route_comp >= 0.999:
            break
    return frames


def _save_gif(frames: list[Image.Image], path: Path, size: tuple[int, int], duration_ms: int) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    pal_frames = [
        f.resize(size, Image.Resampling.BILINEAR).quantize(colors=128, method=Image.Quantize.MEDIANCUT)
        for f in frames
    ]
    pal_frames[0].save(
        path,
        save_all=True,
        append_images=pal_frames[1:],
        duration=duration_ms,
        loop=0,
        optimize=True,
    )
    print(f"Saved GIF {path.name}: {len(pal_frames)} frames, {path.stat().st_size / 1024:.1f} KB")


def _letterbox(im: Image.Image, target_w: int = 1280, target_h: int = 720, footer: str = "") -> Image.Image:
    canvas = Image.new("RGB", (target_w, target_h), (14, 18, 24))
    max_h = target_h - (46 if footer else 0)
    scale = min(target_w / im.width, max_h / im.height)
    nw, nh = int(im.width * scale), int(im.height * scale)
    resized = im.resize((nw, nh), Image.Resampling.LANCZOS)
    canvas.paste(resized, ((target_w - nw) // 2, (max_h - nh) // 2))
    if footer:
        draw = ImageDraw.Draw(canvas)
        draw.rectangle([0, target_h - 46, target_w, target_h], fill=(20, 26, 36))
        draw.text((28, target_h - 30), footer, fill=(235, 244, 255), font=_load_font(17))
    return canvas


def _title_card(title: str, subtitle: str, bullets: list[str], w: int = 1280, h: int = 720) -> Image.Image:
    im = Image.new("RGB", (w, h), (14, 18, 24))
    d = ImageDraw.Draw(im)
    d.rectangle([0, 0, w, 12], fill=(43, 140, 190))
    d.text((80, 110), title, fill=(240, 248, 255), font=_load_font(34))
    d.text((80, 165), subtitle, fill=(110, 200, 240), font=_load_font(18))
    y = 235
    f_body = _load_font(18)
    for b in bullets:
        d.text((90, y), f"- {b}", fill=(215, 224, 235), font=f_body)
        y += 44
    return im


def main() -> None:
    parser = argparse.ArgumentParser(description="Record v2.5 closed-loop GIFs, sensor snapshot, and demo MP4.")
    parser.add_argument("--weights", type=Path, default=DEFAULT_ONNX_YOLO if DEFAULT_ONNX_YOLO.exists() else DEFAULT_WEIGHTS)
    parser.add_argument("--port", type=int, default=50072)
    args = parser.parse_args()

    detector = _build_detector(args.weights)
    agent = MiniCarPerceptionAgent(detector)

    by_e4 = {s["name"]: s for s in SCENARIOS}
    vv_list = build_vv_scenarios()
    lead_spec = next(s for s in vv_list if s.track == "ring" and s.category == "lead_brake")
    ped_spec = next(s for s in vv_list if s.track == "ring" and s.category == "pedestrian_cross")
    cut_spec = next(s for s in vv_list if s.track == "chicane" and s.category == "cut_in")

    media_dir = REPO_ROOT / "docs" / "media"
    img_dir = REPO_ROOT / "docs" / "images"
    media_dir.mkdir(parents=True, exist_ok=True)
    img_dir.mkdir(parents=True, exist_ok=True)

    with launch_ue_lockstep(port=args.port, log_name="MiniCarMedia.log") as addr:
        client = TwinLockstepClient(address=addr, timeout=20.0)
        client.wait_until_ready(timeout=60.0)

        # 0. Multimodal 2x2 snapshot
        _generate_multimodal_figure(client, agent, img_dir / "v2_multimodal_sensors.png")

        # 1. E4 closed-loop clips (ONNX)
        chicane_frames = _record_e4_episode(
            client, agent, by_e4["chicane_unseen_clear_lap"], max_time_s=36.0, tag="chicane/holdout"
        )
        red_frames = _record_e4_episode(
            client, agent, by_e4["ring_red_to_green_cycle"], max_time_s=8.5, tag="red->green cycle"
        )
        hazard_frames = _record_e4_episode(
            client, agent, by_e4["chicane_unseen_hazard_stop"], max_time_s=5.5, tag="unseen hazard"
        )

        # 2. Dynamic Traffic V&V clips (with 2D LiDAR radar)
        vv_lead = _record_vv_clip(client, agent, lead_spec, max_steps=160, label="V&V: Lead Brake")
        vv_ped = _record_vv_clip(client, agent, ped_spec, max_steps=180, label="V&V: Pedestrian Cross")
        vv_cut = _record_vv_clip(client, agent, cut_spec, max_steps=160, label="V&V: Cut-In (chicane)")

    # Save GIFs
    _save_gif(chicane_frames[::5], media_dir / "minicar_chicane_lap.gif", (480, 360), duration_ms=120)

    red_sub = red_frames[::3]
    haz_sub = hazard_frames[::3]
    n_pair = max(len(red_sub), len(haz_sub))
    paired: list[Image.Image] = []
    for i in range(n_pair):
        left = red_sub[min(i, len(red_sub) - 1)].resize((384, 288), Image.Resampling.BILINEAR)
        right = haz_sub[min(i, len(haz_sub) - 1)].resize((384, 288), Image.Resampling.BILINEAR)
        canvas = Image.new("RGB", (768, 288))
        canvas.paste(left, (0, 0))
        canvas.paste(right, (384, 0))
        paired.append(canvas)
    _save_gif(paired, media_dir / "minicar_red_light_and_hazard.gif", (768, 288), duration_ms=110)

    vv_combined = vv_lead[::3] + vv_ped[::3] + vv_cut[::3]
    _save_gif(vv_combined, media_dir / "minicar_v2_dynamic_vv.gif", (800, 320), duration_ms=110)

    # Compile H.264 MP4 demo video (~40s @ 20 fps, < 15 MiB)
    ffmpeg = imageio_ffmpeg.get_ffmpeg_exe()
    with tempfile.TemporaryDirectory() as tmp:
        tmp_dir = Path(tmp)
        seq: list[Image.Image] = []

        def add_hold(frame: Image.Image, seconds: float) -> None:
            for _ in range(int(round(seconds * 20))):
                seq.append(frame)

        add_hold(
            _title_card(
                "MiniCar Twin v2.5",
                "UE 5.8 C++ Lockstep Simulation | Multimodal V&V | Data Engine | IL/RL | ONNX | ROS 2 Jazzy",
                [
                    "TwinCore v0.4.0: 200 Hz Lockstep + RGB + SCS_SceneDepth + TwinScan2D LiDAR + IMU",
                    "Closed-Loop E4 (ONNX): 6/6 PASS (max lane err 0.0057-0.0739 m, 0 violations)",
                    "24-Scenario Dynamic V&V: 22/24 PASS, 0 collisions + ASAM .xodr/.xosc + .db3 Replay",
                    "Data Engine (E6): +6.50 pp on untouched chicane/final_holdout (0.8586 -> 0.9236)",
                    "Policy Learning: DAgger -83.5% error vs Pure BC | PPO -nullrhi 484 steps/s (2.94 cm)",
                    "Dynamic Bicycle Friction DR: mu=0.25 braking +63.1% | UE 29/29 & Pytest 56/56 PASS",
                ],
            ),
            3.0,
        )

        slides = (
            ("v2_multimodal_sensors.png", "Multimodal Lockstep: RGB + ONNX YOLO, SCS_SceneDepth, TwinScan2D LiDAR & Lane Seg GT"),
            ("e4_closed_loop.png", "E4 Closed-Loop Suite (ONNX Runtime): 6/6 PASS across Signal, Stop-Sign & Hazard"),
            ("vv_latency_curve.png", "24-Scenario V&V & 0-150 ms Control Latency Stress Sweep (22/24 PASS, 0 Collisions)"),
            ("e6_data_engine.png", "E6 Two-Tier Holdout Data Engine: Failure Mining + Targeted Synthesis (+6.50 pp AP)"),
            ("il_bc_vs_dagger.png", "Imitation Learning: Pure BC Covariate Shift vs DAgger (3R) Recovery (-83.5% Err)"),
            ("rl_reward_ablation.png", "Online PPO (-nullrhi 484 steps/s): Sparse Reward Hacking vs Shaped (2.94 cm)"),
            ("onnx_latency.png", "Ultralytics-Free ONNX Runtime Deployment: 2.47x-11.67x CPU Speedup & 1e-07 Parity"),
            ("p3_friction_stability.png", "Phase 3 Dynamic Bicycle & Road Friction DR: Stopping Distance & Cornering Slip"),
        )
        for img_name, caption in slides:
            p = img_dir / img_name
            if p.exists():
                add_hold(_letterbox(Image.open(p).convert("RGB"), footer=caption), 2.0)

        for f in vv_combined:
            seq.append(_letterbox(f, footer="Phase 1 Dynamic Traffic V&V: Lead Brake, Pedestrian Cross & Cut-In + TwinScan2D LiDAR"))

        for f in paired:
            seq.append(_letterbox(f, footer="E4 Closed-Loop (ONNX): Red->Green Wait & Unseen chicane/holdout Hazard Stop"))

        for f in chicane_frames[::3]:
            seq.append(_letterbox(f, footer="E4 Closed-Loop (ONNX): Full 18.63 m Unseen chicane/holdout Lap (6/6 PASS)"))

        for i, im in enumerate(seq):
            im.save(tmp_dir / f"f_{i:05d}.jpg", quality=90)

        mp4_out = media_dir / "minicar_twin_demo.mp4"
        cmd = [
            ffmpeg,
            "-y",
            "-framerate",
            "20",
            "-i",
            str(tmp_dir / "f_%05d.jpg"),
            "-c:v",
            "libx264",
            "-pix_fmt",
            "yuv420p",
            "-crf",
            "24",
            "-movflags",
            "+faststart",
            str(mp4_out),
        ]
        subprocess.run(cmd, check=True)
        print(f"Saved MP4 {mp4_out.name}: {len(seq)/20:.1f} s, {mp4_out.stat().st_size / (1024*1024):.2f} MB")


if __name__ == "__main__":
    main()
