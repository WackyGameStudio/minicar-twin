"""Record real UE5 Lockstep closed-loop GIFs and H.264 demo MP4 for MiniCarTwin."""

from __future__ import annotations

import argparse
import subprocess
import tempfile
from pathlib import Path

import imageio_ffmpeg
import numpy as np
from PIL import Image, ImageDraw

from minicar_twin.drive.agent import MiniCarPerceptionAgent
from minicar_twin.drive.run_e4 import DEFAULT_WEIGHTS, SCENARIOS, make_yolo_detector, render_overlay
from minicar_twin.paths import REPO_ROOT
from minicar_twin.ue_runner import launch_ue_lockstep
from twin_common.lockstep import TwinLockstepClient


def _record_episode(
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
    obs = client.reset_episode(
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
    max_h = target_h - (44 if footer else 0)
    scale = min(target_w / im.width, max_h / im.height)
    nw, nh = int(im.width * scale), int(im.height * scale)
    resized = im.resize((nw, nh), Image.Resampling.LANCZOS)
    canvas.paste(resized, ((target_w - nw) // 2, (max_h - nh) // 2))
    if footer:
        draw = ImageDraw.Draw(canvas)
        draw.rectangle([0, target_h - 44, target_w, target_h], fill=(20, 26, 36))
        draw.text((28, target_h - 30), footer, fill=(235, 244, 255))
    return canvas


def _title_card(title: str, subtitle: str, bullets: list[str], w: int = 1280, h: int = 720) -> Image.Image:
    im = Image.new("RGB", (w, h), (14, 18, 24))
    d = ImageDraw.Draw(im)
    d.rectangle([0, 0, w, 10], fill=(43, 140, 190))
    d.text((80, 140), title, fill=(240, 248, 255))
    d.text((80, 190), subtitle, fill=(110, 200, 240))
    y = 265
    for b in bullets:
        d.text((100, y), f"- {b}", fill=(215, 224, 235))
        y += 42
    return im


def main() -> None:
    parser = argparse.ArgumentParser(description="Record real closed-loop GIFs and demo MP4 for MiniCarTwin.")
    parser.add_argument("--weights", type=Path, default=DEFAULT_WEIGHTS)
    parser.add_argument("--port", type=int, default=50072)
    args = parser.parse_args()

    detector = make_yolo_detector(args.weights)
    agent = MiniCarPerceptionAgent(detector)

    by_name = {s["name"]: s for s in SCENARIOS}
    media_dir = REPO_ROOT / "docs" / "media"
    img_dir = REPO_ROOT / "docs" / "images"
    media_dir.mkdir(parents=True, exist_ok=True)

    with launch_ue_lockstep(port=args.port, log_name="MiniCarMedia.log") as addr:
        client = TwinLockstepClient(address=addr, timeout=20.0)
        client.wait_until_ready(timeout=60.0)

        chicane_frames = _record_episode(
            client,
            agent,
            by_name["chicane_unseen_clear_lap"],
            max_time_s=36.0,
            tag="chicane/holdout",
        )
        red_frames = _record_episode(
            client,
            agent,
            by_name["ring_red_to_green_cycle"],
            max_time_s=8.0,
            tag="red->green cycle",
        )
        hazard_frames = _record_episode(
            client,
            agent,
            by_name["chicane_unseen_hazard_stop"],
            max_time_s=5.5,
            tag="unseen hazard",
        )

    # 1. Closed-loop chicane unseen lap GIF (every 5th frame = 0.25 s sim per frame, played at ~120 ms = 2x speed)
    _save_gif(chicane_frames[::5], media_dir / "minicar_chicane_lap.gif", (480, 360), duration_ms=120)

    # 2. Side-by-side Red Light Wait->Green & Hazard Emergency Stop GIF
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

    # 3. Compile H.264 MP4 demo video (~32s @ 20 fps)
    ffmpeg = imageio_ffmpeg.get_ffmpeg_exe()
    with tempfile.TemporaryDirectory() as tmp:
        tmp_dir = Path(tmp)
        seq: list[Image.Image] = []

        def add_hold(frame: Image.Image, seconds: float) -> None:
            for _ in range(int(round(seconds * 20))):
                seq.append(frame)

        add_hold(
            _title_card(
                "MiniCar Twin v1.0",
                "UE5.8 C++ Lockstep Simulation | Synthetic DR | YOLO11n + CV Closed-Loop | ROS 2 Jazzy",
                [
                    "Synchronous TwinCore v0.3.0 Lockstep gRPC (200 Hz fixed physics + 640x480 RGB capture)",
                    "Analytical 3D->2D YOLO Datagen: train_base (240), train_dr (340), unseen holdout (120)",
                    "E5 DR Improvement (chicane/holdout): mAP@50:95 +3.72 pp (0.9109), Precision +2.43 pp (0.9813)",
                    "E4 Closed-Loop: Unseen 18.63 m Chicane Lap (0.0918 m max err), Hazard Stops 2/2 PASS",
                ],
            ),
            3.0,
        )

        for img_name, caption in (
            ("a_track_v0_chase.jpg", "Training Track (ring / default) - UE5 Chase Camera"),
            ("chicane_chase.jpg", "Unseen Holdout Track (chicane / holdout) - UE5 Chase Camera"),
            ("dr_comparison_grid.png", "3D->2D Auto-Labeled Datasets across Base, DR, and Unseen Holdout"),
            ("e5_dr_ablation.png", "E5 Domain Randomization Ablation on Unseen chicane/holdout (RTX 5060 YOLO11n)"),
        ):
            p = img_dir / img_name
            if p.exists():
                add_hold(_letterbox(Image.open(p).convert("RGB"), footer=caption), 2.5)

        # Play 2x sped-up side-by-side red->green + hazard clip (10 Hz effective sampled at 20 fps -> step=2, hold=1)
        for i in range(0, n_pair):
            f_pair = paired[i]
            seq.append(_letterbox(f_pair, footer="E4 Closed-Loop: Red-to-Green Traffic Signal Wait & Unseen Hazard Emergency Stop"))

        # Play 3x sped-up chicane unseen lap (~200 frames -> ~10s at 20 fps)
        for f in chicane_frames[::3]:
            seq.append(_letterbox(f, footer="E4 Closed-Loop: Full 18.63 m Unseen chicane/holdout Lap (max lane error 0.0918 m)"))

        for i, im in enumerate(seq):
            im.save(tmp_dir / f"f_{i:05d}.jpg", quality=92)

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
            "23",
            "-movflags",
            "+faststart",
            str(mp4_out),
        ]
        subprocess.run(cmd, check=True)
        print(f"Saved MP4 {mp4_out.name}: {len(seq)/20:.1f} s, {mp4_out.stat().st_size / (1024*1024):.2f} MB")


if __name__ == "__main__":
    main()
