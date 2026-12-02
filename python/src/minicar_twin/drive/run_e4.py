"""Closed-loop UE5 Lockstep evaluation batch (E4) using YOLO + CV lane tracker."""

from __future__ import annotations

import argparse
from contextlib import nullcontext
import json
from pathlib import Path
from typing import Callable

import numpy as np
from PIL import Image, ImageDraw

from minicar_twin.datagen.projector import CLASS_NAMES
from minicar_twin.drive.agent import AgentDecision, Detection, MiniCarPerceptionAgent
from minicar_twin.paths import REPO_ROOT
from minicar_twin.ue_runner import launch_ue_lockstep
from twin_common.lockstep import TwinLockstepClient

DEFAULT_WEIGHTS = REPO_ROOT / "data" / "runs" / "yolo_dr" / "weights" / "best.pt"


def make_yolo_detector(
    weights_path: Path,
    conf_thresh: float = 0.35,
    device: str | int = "auto",
) -> Callable[[np.ndarray], list[Detection]]:
    import torch
    from ultralytics import YOLO

    resolved_device: str | int = (0 if torch.cuda.is_available() else "cpu") if device == "auto" else device
    model = YOLO(str(weights_path))

    def _detect(rgb: np.ndarray) -> list[Detection]:
        # Ultralytics expects BGR if numpy array is passed; convert RGB -> BGR
        bgr = rgb[:, :, ::-1]
        res = model.predict(bgr, imgsz=480, conf=conf_thresh, device=resolved_device, verbose=False)[0]
        out: list[Detection] = []
        if res.boxes is None:
            return out
        xywhn = res.boxes.xywhn.cpu().numpy()
        confs = res.boxes.conf.cpu().numpy()
        clss = res.boxes.cls.cpu().numpy().astype(int)
        for (xc, yc, w, h), conf, cid in zip(xywhn, confs, clss):
            name = CLASS_NAMES[cid] if 0 <= cid < len(CLASS_NAMES) else str(cid)
            out.append(Detection(name, float(conf), float(xc), float(yc), float(w), float(h)))
        return out

    return _detect


def render_overlay(rgb: np.ndarray, decision: AgentDecision, tag: str) -> Image.Image:
    img = Image.fromarray(rgb, mode="RGB")
    draw = ImageDraw.Draw(img)
    w, h = img.size
    colors = {
        "traffic_light_red": (255, 64, 64),
        "traffic_light_green": (50, 230, 90),
        "sign_stop": (255, 165, 40),
        "hazard": (255, 220, 40),
    }
    for d in decision.detections:
        x1 = int((d.xc - 0.5 * d.w) * w)
        y1 = int((d.yc - 0.5 * d.h) * h)
        x2 = int((d.xc + 0.5 * d.w) * w)
        y2 = int((d.yc + 0.5 * d.h) * h)
        c = colors.get(d.class_name, (255, 255, 255))
        draw.rectangle([x1, y1, x2, y2], outline=c, width=2)
        draw.text((x1 + 2, max(0, y1 - 12)), f"{d.class_name} {d.conf:.2f}", fill=c)

    if decision.lane.found:
        tx = int(round(decision.lane.target_x_px))
        draw.line([(tx, int(0.70 * h)), (tx, int(0.92 * h))], fill=(0, 220, 255), width=3)
    draw.rectangle([4, 4, 420, 26], fill=(15, 20, 28))
    draw.text(
        (10, 8),
        f"{tag} | mode={decision.mode} | v={decision.speed_mps:.2f}m/s steer={decision.steer_rad:+.2f}rad",
        fill=(240, 248, 255),
    )
    return img


def run_scenario(
    client: TwinLockstepClient,
    agent: MiniCarPerceptionAgent,
    spec: dict,
    *,
    num_substeps: int = 10,
    dt_step: float = 0.05,
    capture_frame_hook: Callable[[Image.Image], None] | None = None,
) -> dict:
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

    modes_seen: list[str] = []
    min_speed = 999.0
    max_lat_err = 0.0
    captured = False
    steps = 0
    max_steps = int(round(spec["max_time_s"] / dt_step))

    while steps < max_steps:
        rgb = np.frombuffer(obs.img_rgb, dtype=np.uint8).reshape(obs.img_height, obs.img_width, 3)
        decision = agent.step(rgb, dt_step)
        modes_seen.append(decision.mode)
        max_lat_err = max(max_lat_err, abs(obs.lateral_offset_m - (-0.20)))

        if (
            capture_frame_hook is not None
            and not captured
            and decision.detections
            and (decision.mode != "CRUISE" or steps > 20)
        ):
            capture_frame_hook(render_overlay(rgb, decision, spec["name"]))
            captured = True

        obs = client.step_and_observe(
            speed_mps=decision.speed_mps,
            steer_rad=decision.steer_rad,
            num_steps=num_substeps,
            capture_camera=True,
        )
        steps += 1
        min_speed = min(min_speed, abs(obs.speed))

        if obs.off_track or obs.collision:
            break
        if spec["goal"] == "lap" and obs.lap_count >= 1:
            break
        if spec["goal"] == "progress" and obs.progress_m >= spec["target_progress_m"]:
            break
        if spec["goal"] == "stop_hazard" and obs.sim_time >= 6.0:
            break

    passed = (not obs.off_track) and (not obs.collision) and (not obs.red_light_violation) and (not obs.stop_sign_violation)
    if spec["goal"] == "lap":
        passed = passed and (obs.lap_count >= 1)
    elif spec["goal"] == "progress":
        passed = passed and (obs.progress_m >= spec["target_progress_m"]) and ("STOP_SIGN_DWELL" in modes_seen)
    elif spec["goal"] == "stop_hazard":
        passed = passed and ("HAZARD_STOP" in modes_seen) and (min_speed < 0.05)
    if spec.get("require_red_wait"):
        passed = passed and ("RED_LIGHT_WAIT" in modes_seen) and (min_speed < 0.05)

    return {
        "name": spec["name"],
        "layout": spec["layout_id"],
        "style": spec["style_id"],
        "goal": spec["goal"],
        "passed": bool(passed),
        "sim_time_s": round(obs.sim_time, 2),
        "progress_m": round(obs.progress_m, 3),
        "lap_count": obs.lap_count,
        "max_lane_error_m": round(max_lat_err, 4),
        "min_speed_mps": round(min_speed, 4),
        "off_track": obs.off_track,
        "collision": obs.collision,
        "red_light_violation": obs.red_light_violation,
        "stop_sign_violation": obs.stop_sign_violation,
        "modes_triggered": sorted(set(modes_seen)),
    }


SCENARIOS = [
    {
        "name": "ring_clear_lap",
        "seed": 11,
        "layout_id": "ring",
        "style_id": "default",
        "traffic_light_state": "green",
        "hazard_enabled": False,
        "hazard_s": 0.0,
        "start_s": 0.40,
        "lateral_offset_m": -0.20,
        "goal": "lap",
        "max_time_s": 45.0,
    },
    {
        "name": "ring_red_to_green_cycle",
        "seed": 12,
        "layout_id": "ring",
        "style_id": "default",
        "traffic_light_state": "cycle",
        "hazard_enabled": False,
        "hazard_s": 0.0,
        "start_s": 0.25,
        "lateral_offset_m": -0.20,
        "goal": "lap",
        "require_red_wait": True,
        "max_time_s": 50.0,
    },
    {
        "name": "ring_stop_sign_pause",
        "seed": 13,
        "layout_id": "ring",
        "style_id": "default",
        "traffic_light_state": "green",
        "hazard_enabled": False,
        "hazard_s": 0.0,
        "start_s": 9.10,
        "lateral_offset_m": -0.20,
        "goal": "progress",
        "target_progress_m": 3.0,
        "max_time_s": 20.0,
    },
    {
        "name": "ring_hazard_stop",
        "seed": 14,
        "layout_id": "ring",
        "style_id": "default",
        "traffic_light_state": "green",
        "hazard_enabled": True,
        "hazard_s": 5.20,
        "start_s": 3.60,
        "lateral_offset_m": -0.20,
        "goal": "stop_hazard",
        "max_time_s": 8.0,
    },
    {
        "name": "chicane_unseen_clear_lap",
        "seed": 21,
        "layout_id": "chicane",
        "style_id": "holdout",
        "traffic_light_state": "green",
        "hazard_enabled": False,
        "hazard_s": 0.0,
        "start_s": 0.40,
        "lateral_offset_m": -0.20,
        "goal": "lap",
        "max_time_s": 50.0,
        "sun_pitch_deg": -44.0,
        "exposure_ev": 12.2,
    },
    {
        "name": "chicane_unseen_hazard_stop",
        "seed": 22,
        "layout_id": "chicane",
        "style_id": "holdout",
        "traffic_light_state": "green",
        "hazard_enabled": True,
        "hazard_s": 15.80,
        "start_s": 13.90,
        "lateral_offset_m": -0.20,
        "goal": "stop_hazard",
        "max_time_s": 8.0,
        "sun_pitch_deg": -58.0,
        "exposure_ev": 12.7,
    },
]


def main() -> None:
    parser = argparse.ArgumentParser(description="Run closed-loop E4 evaluation scenarios in MiniCarTwin UE5.")
    parser.add_argument("--weights", type=Path, default=DEFAULT_WEIGHTS)
    parser.add_argument("--backend", choices=("torch", "onnx"), default="torch", help="Detector runtime backend.")
    parser.add_argument("--address", default="127.0.0.1:50071")
    parser.add_argument("--launch-ue", action="store_true")
    parser.add_argument("--port", type=int, default=50071)
    parser.add_argument("--device", default="auto", help="YOLO inference device ('auto', 'cpu', or CUDA index)")
    args = parser.parse_args()

    if args.backend == "onnx" or args.weights.suffix.lower() == ".onnx":
        from minicar_twin.infer.onnx_runtime import OnnxYoloDetector

        onnx_path = args.weights if args.weights.suffix.lower() == ".onnx" else (REPO_ROOT / "data" / "models" / "yolo11n_minicar.onnx")
        detector = OnnxYoloDetector(onnx_path, conf_thresh=0.35)
    else:
        detector = make_yolo_detector(args.weights, device=args.device)
    agent = MiniCarPerceptionAgent(detector)

    docs_img_dir = REPO_ROOT / "docs" / "images"
    docs_img_dir.mkdir(parents=True, exist_ok=True)
    out_dir = REPO_ROOT / "results" / "e4"
    out_dir.mkdir(parents=True, exist_ok=True)

    captured_frames: dict[str, Image.Image] = {}
    ctx = launch_ue_lockstep(port=args.port, log_name="MiniCarE4.log") if args.launch_ue else nullcontext(args.address)
    with ctx as addr:
        client = TwinLockstepClient(address=addr, timeout=20.0)
        client.wait_until_ready(timeout=60.0)
        results = []
        for spec in SCENARIOS:
            def _hook(im: Image.Image, name: str = spec["name"]) -> None:
                captured_frames[name] = im

            res = run_scenario(client, agent, spec, capture_frame_hook=_hook)
            print(json.dumps(res), flush=True)
            results.append(res)

    # Save 2x1 annotated panel if available
    panels = [
        captured_frames.get("ring_red_to_green_cycle"),
        captured_frames.get("chicane_unseen_hazard_stop"),
    ]
    valid_panels = [p for p in panels if p is not None]
    if valid_panels:
        w = sum(p.width for p in valid_panels)
        h = max(p.height for p in valid_panels)
        canvas = Image.new("RGB", (w, h))
        x = 0
        for p in valid_panels:
            canvas.paste(p, (x, 0))
            x += p.width
        canvas.save(docs_img_dir / "e4_closed_loop.png")

    pass_count = sum(1 for r in results if r["passed"])
    payload = {"passed": pass_count, "total": len(results), "scenarios": results}
    (out_dir / "scenarios.json").write_text(json.dumps(payload, indent=2), encoding="utf-8")

    md = [
        "# E4: Closed-Loop Vision + YOLO Lockstep Evaluation",
        "",
        f"Overall: **{pass_count}/{len(results)} scenarios passed** (model: `{args.weights.name}`).",
        "",
        "| Scenario | Layout / Style | Goal | Passed | Time (s) | Progress (m) | Max Lane Err (m) | Infractions | Modes |",
        "|---|---|---|---|---:|---:|---:|---|---|",
    ]
    for r in results:
        infr = []
        if r["off_track"]:
            infr.append("off_track")
        if r["collision"]:
            infr.append("collision")
        if r["red_light_violation"]:
            infr.append("red_light")
        if r["stop_sign_violation"]:
            infr.append("stop_sign")
        infr_str = "none" if not infr else ",".join(infr)
        md.append(
            f"| `{r['name']}` | `{r['layout']}/{r['style']}` | {r['goal']} | {'PASS' if r['passed'] else 'FAIL'} "
            f"| {r['sim_time_s']:.2f} | {r['progress_m']:.2f} | {r['max_lane_error_m']:.4f} | {infr_str} | {', '.join(r['modes_triggered'])} |"
        )
    (out_dir / "summary.md").write_text("\n".join(md) + "\n", encoding="utf-8")


if __name__ == "__main__":
    main()
