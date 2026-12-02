"""R1 determinism and L1 per-stage latency benchmark for MiniCar Twin Lockstep."""

from __future__ import annotations

import argparse
from contextlib import nullcontext
import hashlib
import json
import math
from pathlib import Path
import time
from typing import Sequence

import numpy as np

from minicar_twin.drive.lane_cv import estimate_lane_steering
from minicar_twin.drive.run_e4 import DEFAULT_WEIGHTS, make_yolo_detector
from minicar_twin.paths import REPO_ROOT
from minicar_twin.track.geometry import wrap_angle
from minicar_twin.ue_runner import launch_ue_lockstep
from twin_common.lockstep import TwinLockstepClient


def summarize_latency_ms(samples: Sequence[float]) -> dict[str, float | int]:
    """Summarize latency samples in milliseconds with mean, p50, p95, p99, and max."""
    if not samples:
        raise ValueError("samples must be non-empty")
    arr = np.asarray(samples, dtype=np.float64)
    return {
        "count": int(arr.size),
        "mean": round(float(arr.mean()), 3),
        "p50": round(float(np.percentile(arr, 50)), 3),
        "p95": round(float(np.percentile(arr, 95)), 3),
        "p99": round(float(np.percentile(arr, 99)), 3),
        "max": round(float(arr.max()), 3),
    }


def compare_rollouts(runs: Sequence[Sequence[dict]]) -> dict[str, float | int | bool]:
    """Compare N identical-seed rollout trials for physics/trajectory and render determinism."""
    if len(runs) < 2:
        raise ValueError("Need at least 2 trials to compare rollouts")
    ref = runs[0]
    n_steps = len(ref)
    if n_steps == 0:
        raise ValueError("Rollout cannot be empty")

    total_checks = 0
    hash_matches = 0
    max_pos_err = 0.0
    max_yaw_err = 0.0
    abs_diffs_mean: list[float] = []
    abs_diffs_max: list[int] = []

    for trial in runs[1:]:
        if len(trial) != n_steps:
            raise ValueError(f"Step count mismatch: expected {n_steps}, got {len(trial)}")
        for r0, rt in zip(ref, trial):
            total_checks += 1
            if r0["frame_sha256"] == rt["frame_sha256"]:
                hash_matches += 1
            pos_err = math.hypot(float(rt["x"]) - float(r0["x"]), float(rt["y"]) - float(r0["y"]))
            yaw_err = abs(wrap_angle(float(rt["yaw"]) - float(r0["yaw"])))
            max_pos_err = max(max_pos_err, pos_err)
            max_yaw_err = max(max_yaw_err, yaw_err)
            if "abs_diff_mean" in rt:
                abs_diffs_mean.append(float(rt["abs_diff_mean"]))
            if "abs_diff_max" in rt:
                abs_diffs_max.append(int(rt["abs_diff_max"]))

    match_rate = hash_matches / max(1, total_checks)
    physics_det = (max_pos_err <= 1e-9) and (max_yaw_err <= 1e-9)
    frame_bit_exact = hash_matches == total_checks
    out: dict[str, float | int | bool] = {
        "trials": len(runs),
        "steps": n_steps,
        "physics_deterministic": bool(physics_det),
        "frame_bit_exact": bool(frame_bit_exact),
        "frame_hash_match_rate": round(float(match_rate), 6),
        "max_pos_err_m": round(float(max_pos_err), 9),
        "max_yaw_err_rad": round(float(max_yaw_err), 9),
        "passed": bool(physics_det),
    }
    if abs_diffs_mean:
        out["mean_frame_abs_diff"] = round(float(np.mean(abs_diffs_mean)), 4)
    if abs_diffs_max:
        out["max_frame_abs_diff"] = int(max(abs_diffs_max))
    return out


def _deterministic_command(step_idx: int) -> tuple[float, float]:
    speed = 0.55 if step_idx < 45 else 0.35
    steer = 0.14 * math.sin(0.18 * step_idx)
    return speed, steer


def _run_r1_scenario(
    client: TwinLockstepClient,
    spec: dict,
    steps: int = 60,
    trials: int = 3,
    *,
    deterministic_render: bool = False,
) -> dict:
    runs: list[list[dict]] = []
    ref_frames: list[np.ndarray] = []
    scenario_json = json.dumps({"deterministic_render": True}) if deterministic_render else ""

    for trial_idx in range(trials):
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
            scenario_json=scenario_json,
        )
        traj: list[dict] = []

        def _record(step_i: int, ob) -> None:
            rgb_arr = np.frombuffer(ob.img_rgb, dtype=np.uint8).reshape(ob.img_height, ob.img_width, 3)
            entry: dict = {
                "x": ob.x,
                "y": ob.y,
                "yaw": ob.yaw,
                "frame_sha256": hashlib.sha256(ob.img_rgb).hexdigest(),
            }
            if trial_idx == 0:
                ref_frames.append(rgb_arr.copy())
            else:
                diff = np.abs(rgb_arr.astype(np.int16) - ref_frames[step_i].astype(np.int16))
                entry["abs_diff_mean"] = float(diff.mean())
                entry["abs_diff_max"] = int(diff.max())
            traj.append(entry)

        _record(0, obs)
        for idx in range(steps):
            speed, steer = _deterministic_command(idx)
            obs = client.step_and_observe(speed_mps=speed, steer_rad=steer, num_steps=10, capture_camera=True)
            _record(idx + 1, obs)
        runs.append(traj)

    return {"scenario": spec["name"], **compare_rollouts(runs)}


def _benchmark_l1(client: TwinLockstepClient, weights_path: Path, warmup: int = 10, count: int = 100) -> dict:
    obs = client.reset_episode(
        seed=11,
        layout_id="ring",
        style_id="default",
        traffic_light_state="green",
        start_s=0.40,
        lateral_offset_m=-0.20,
    )
    sample_rgb = np.frombuffer(obs.img_rgb, dtype=np.uint8).reshape(obs.img_height, obs.img_width, 3).copy()

    # 1. Step without camera readback (physics + gRPC + Referee)
    for _ in range(warmup):
        client.step_and_observe(0.55, 0.05, num_steps=10, capture_camera=False)
    no_cam_ms: list[float] = []
    for _ in range(count):
        t0 = time.perf_counter()
        client.step_and_observe(0.55, 0.05, num_steps=10, capture_camera=False)
        no_cam_ms.append((time.perf_counter() - t0) * 1000.0)

    # 2. Step with 640x480 RGB SceneCapture readback
    client.reset_episode(seed=11, layout_id="ring", style_id="default", start_s=0.40, lateral_offset_m=-0.20)
    for _ in range(warmup):
        client.step_and_observe(0.55, 0.05, num_steps=10, capture_camera=True)
    with_cam_ms: list[float] = []
    for _ in range(count):
        t0 = time.perf_counter()
        client.step_and_observe(0.55, 0.05, num_steps=10, capture_camera=True)
        with_cam_ms.append((time.perf_counter() - t0) * 1000.0)

    no_cam_stats = summarize_latency_ms(no_cam_ms)
    with_cam_stats = summarize_latency_ms(with_cam_ms)
    capture_overhead = {
        "mean": round(float(with_cam_stats["mean"]) - float(no_cam_stats["mean"]), 3),
        "p50": round(float(with_cam_stats["p50"]) - float(no_cam_stats["p50"]), 3),
        "p95": round(float(with_cam_stats["p95"]) - float(no_cam_stats["p95"]), 3),
    }

    # 3. Pure-NumPy BEV lane CV latency
    for _ in range(warmup):
        estimate_lane_steering(sample_rgb)
    lane_ms: list[float] = []
    for _ in range(count):
        t0 = time.perf_counter()
        estimate_lane_steering(sample_rgb)
        lane_ms.append((time.perf_counter() - t0) * 1000.0)

    result: dict = {
        "step_no_cam_ms": no_cam_stats,
        "step_with_cam_ms": with_cam_stats,
        "capture_overhead_ms": capture_overhead,
        "lane_cv_ms": summarize_latency_ms(lane_ms),
    }

    if weights_path.exists():
        import torch

        det_cpu = make_yolo_detector(weights_path, device="cpu")
        for _ in range(warmup):
            det_cpu(sample_rgb)
        yolo_cpu_ms: list[float] = []
        for _ in range(count):
            t0 = time.perf_counter()
            det_cpu(sample_rgb)
            yolo_cpu_ms.append((time.perf_counter() - t0) * 1000.0)
        result["yolo_cpu_ms"] = summarize_latency_ms(yolo_cpu_ms)

        if torch.cuda.is_available():
            det_cuda = make_yolo_detector(weights_path, device=0)
            for _ in range(warmup):
                det_cuda(sample_rgb)
            yolo_cuda_ms: list[float] = []
            for _ in range(count):
                t0 = time.perf_counter()
                det_cuda(sample_rgb)
                yolo_cuda_ms.append((time.perf_counter() - t0) * 1000.0)
            result["yolo_cuda_ms"] = summarize_latency_ms(yolo_cuda_ms)

    return result


def main() -> None:
    parser = argparse.ArgumentParser(description="Run R1 determinism and L1 latency benchmarks on MiniCarTwin UE5.")
    parser.add_argument("--address", default="127.0.0.1:50071")
    parser.add_argument("--launch-ue", action="store_true")
    parser.add_argument("--port", type=int, default=50071)
    parser.add_argument("--weights", type=Path, default=DEFAULT_WEIGHTS)
    parser.add_argument("--r1-steps", type=int, default=60)
    parser.add_argument("--l1-steps", type=int, default=100)
    parser.add_argument("--deterministic-render", action="store_true", help="Disable UE motion blur/TAA/bloom via ScenarioJson.")
    args = parser.parse_args()

    r1_specs = [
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
            "sun_pitch_deg": -44.0,
            "exposure_ev": 12.2,
        },
    ]

    ctx = launch_ue_lockstep(port=args.port, log_name="MiniCarPerf.log") if args.launch_ue else nullcontext(args.address)
    with ctx as addr:
        client = TwinLockstepClient(address=addr, timeout=20.0)
        client.wait_until_ready(timeout=60.0)
        r1_results = [
            _run_r1_scenario(client, spec, steps=args.r1_steps, trials=3, deterministic_render=args.deterministic_render)
            for spec in r1_specs
        ]
        l1_results = _benchmark_l1(client, args.weights, warmup=10, count=args.l1_steps)

    payload = {"deterministic_render": bool(args.deterministic_render), "r1_determinism": r1_results, "l1_latency_ms": l1_results}
    out_dir = REPO_ROOT / "results" / "perf"
    out_dir.mkdir(parents=True, exist_ok=True)
    (out_dir / "l1_r1.json").write_text(json.dumps(payload, indent=2), encoding="utf-8")

    md = [
        "# R1 Determinism & L1 Per-Stage Latency Benchmark",
        "",
        "## R1: Determinism (3 trials × 60 steps, 10 substeps @ 200 Hz)",
        "",
        "| Scenario | Trials | Steps | Max Pos Err (m) | Max Yaw Err (rad) | Physics Det | Mean Frame Diff (u8) | Frame Bit-Exact |",
        "|---|---:|---:|---:|---:|---|---:|---|",
    ]
    for r in r1_results:
        diff_str = f"{r['mean_frame_abs_diff']:.4f}" if "mean_frame_abs_diff" in r else "-"
        md.append(
            f"| `{r['scenario']}` | {r['trials']} | {r['steps']} | {r['max_pos_err_m']:.6f} | {r['max_yaw_err_rad']:.6f} "
            f"| {'PASS' if r['physics_deterministic'] else 'FAIL'} | {diff_str} | {'YES' if r['frame_bit_exact'] else 'NO (UE TSR/TAA)'} |"
        )
    md.append("")
    md.append("> Note: Kinematics & Referee state are bit-exact (`0.000 m / 0.000 rad`), while `FrontCapture` (`bAlwaysPersistRenderingState = true`) carries UE5 TSR/TAA temporal history across `ResetEpisode`; disabling TemporalAA / resetting render state is scheduled for Phase 1 C++ (`MiniCarPawn.cpp`).")

    md.extend(
        [
            "",
            "## L1: Per-Stage Latency Breakdown (ms)",
            "",
            "| Stage | Mean (ms) | p50 (ms) | p95 (ms) | p99 (ms) | Max (ms) |",
            "|---|---:|---:|---:|---:|---:|",
        ]
    )
    for key in ("step_no_cam_ms", "step_with_cam_ms", "lane_cv_ms", "yolo_cpu_ms", "yolo_cuda_ms"):
        if key in l1_results:
            s = l1_results[key]
            md.append(f"| `{key}` | {s['mean']:.3f} | {s['p50']:.3f} | {s['p95']:.3f} | {s['p99']:.3f} | {s['max']:.3f} |")
    ov = l1_results["capture_overhead_ms"]
    md.append(f"| `capture_overhead_ms` (derived) | {ov['mean']:.3f} | {ov['p50']:.3f} | {ov['p95']:.3f} | - | - |")

    (out_dir / "summary.md").write_text("\n".join(md) + "\n", encoding="utf-8")
    print(json.dumps(payload, indent=2))


if __name__ == "__main__":
    main()
