"""P3-1: Dynamic bicycle tire-slip and road-friction mu evaluation (dry vs wet vs slick)."""

from __future__ import annotations

import argparse
from contextlib import nullcontext
import json
from pathlib import Path
from typing import Any

import numpy as np
from PIL import Image

from minicar_twin.drive.agent import MiniCarPerceptionAgent
from minicar_twin.drive.lane_cv import estimate_lane_steering
from minicar_twin.drive.run_e4 import DEFAULT_WEIGHTS, make_yolo_detector
from minicar_twin.paths import REPO_ROOT
from minicar_twin.ue_runner import launch_ue_lockstep
from twin_common.lockstep import TwinLockstepClient, unpack_scan_ranges

DEFAULT_MUS = (0.90, 0.65, 0.45, 0.35, 0.25)


def build_friction_scenario_json(
    mu: float,
    *,
    use_dynamic: bool = True,
    target_distance_m: float = 10.0,
    cornering_stiffness_front: float = 22.0,
    cornering_stiffness_rear: float = 24.0,
) -> str:
    """Serialize P3-1 dynamic bicycle and friction parameters into ScenarioJson."""
    return json.dumps(
        {
            "target_distance_m": target_distance_m,
            "deterministic_render": True,
            "use_dynamic_bicycle": bool(use_dynamic),
            "road_friction_mu": float(mu),
            "cornering_stiffness_front": float(cornering_stiffness_front),
            "cornering_stiffness_rear": float(cornering_stiffness_rear),
            "npcs": [],
        }
    )


def _measure_braking_distance(client: TwinLockstepClient, mu: float, *, use_dynamic: bool, initial_speed: float = 1.40) -> float:
    client.reset_episode(
        seed=51,
        layout_id="ring",
        style_id="default",
        traffic_light_state="green",
        start_s=0.20,
        lateral_offset_m=-0.20,
        scenario_json=build_friction_scenario_json(mu, use_dynamic=use_dynamic, target_distance_m=10.0),
    )
    # Accelerate to steady initial_speed along southern straight
    obs = None
    for _ in range(30):
        obs = client.step_and_observe(initial_speed, 0.0, num_steps=10, capture_camera=False, capture_scan=False)
    assert obs is not None
    x0, y0 = obs.x, obs.y
    for _ in range(40):
        obs = client.step_and_observe(0.0, 0.0, num_steps=10, capture_camera=False, capture_scan=False)
        if abs(obs.speed) < 0.02:
            break
    return float(np.hypot(obs.x - x0, obs.y - y0))


def _eval_friction_lap(
    client: TwinLockstepClient,
    detector: Any,
    mu: float,
    *,
    use_dynamic: bool,
    cruise_speed: float,
    track: str = "chicane",
) -> dict[str, Any]:
    style = "holdout" if track == "chicane" else "default"
    obs = client.reset_episode(
        seed=71,
        layout_id=track,
        style_id=style,
        traffic_light_state="green",
        hazard_enabled=False,
        start_s=0.35,
        lateral_offset_m=-0.20,
        scenario_json=build_friction_scenario_json(mu, use_dynamic=use_dynamic, target_distance_m=10.0),
    )
    agent = MiniCarPerceptionAgent(detector=detector, cruise_speed=cruise_speed, slow_speed=min(cruise_speed, 0.45))
    max_lane_err = 0.0
    max_slip_deg = 0.0
    last_obs = obs
    last_metrics: dict[str, Any] = {}

    for _ in range(280):
        rgb = np.frombuffer(last_obs.img_rgb, dtype=np.uint8).reshape(last_obs.img_height, last_obs.img_width, 3)
        scan = unpack_scan_ranges(last_obs) if last_obs.scan_count > 0 else None
        # Pure curve cornering evaluation at target cruise_speed
        lane = estimate_lane_steering(rgb, prev_lane_y=agent.prev_lane_y)
        if lane.found:
            agent.prev_lane_y = lane.target_y_m
            steer = 0.72 * lane.steer_rad + 0.28 * agent.prev_steer
            agent.prev_steer = steer
        else:
            steer = 0.85 * agent.prev_steer
        spd = cruise_speed if abs(steer) <= 0.28 else min(cruise_speed, 0.85 * cruise_speed)

        last_obs = client.step_and_observe(
            speed_mps=spd,
            steer_rad=steer,
            num_steps=10,
            capture_camera=True,
            capture_scan=True,
        )
        max_lane_err = max(max_lane_err, abs(last_obs.lateral_offset_m - (-0.20)))
        if last_obs.metrics_json:
            last_metrics = json.loads(last_obs.metrics_json)
            max_slip_deg = max(max_slip_deg, abs(float(np.rad2deg(last_metrics.get("slip_angle_rad", 0.0)))))
        if last_obs.off_track or float(last_metrics.get("route_completion", 0.0)) >= 0.9999:
            break

    return {
        "track": track,
        "use_dynamic": use_dynamic,
        "mu": round(mu, 2),
        "cruise_speed_mps": cruise_speed,
        "driving_score": round(float(last_metrics.get("driving_score", 0.0)), 4),
        "route_completion": round(float(last_metrics.get("route_completion", 0.0)), 4),
        "off_track": int(last_obs.off_track),
        "max_lane_error_m": round(max_lane_err, 4),
        "max_abs_slip_deg": round(max_slip_deg, 3),
    }


def _save_friction_chart(brake_rows: list[dict[str, Any]], corner_rows: list[dict[str, Any]], out_path: Path) -> None:
    out_path.parent.mkdir(parents=True, exist_ok=True)
    mus = [r["mu"] for r in brake_rows]
    brakes = [r["braking_dist_m"] for r in brake_rows]
    fast_rows = [r for r in corner_rows if r["use_dynamic"] and r["cruise_speed_mps"] > 1.0]
    slips = [r["max_abs_slip_deg"] for r in fast_rows]
    lanes = [r["max_lane_error_m"] for r in fast_rows]

    try:
        import matplotlib

        matplotlib.use("Agg")
        import matplotlib.pyplot as plt

        fig, ax1 = plt.subplots(figsize=(8.0, 4.4), dpi=140)
        ax1.plot(mus, brakes, "o-", color="#d95f02", linewidth=2.2, label="1.4 m/s Emergency Braking Dist (m)")
        ax1.set_xlabel("Road Friction Coefficient mu (Dry 0.90 -> Slick 0.25)")
        ax1.set_ylabel("Braking Distance (m)", color="#d95f02")
        ax1.invert_xaxis()
        ax1.grid(True, linestyle="--", alpha=0.4)

        if len(slips) == len(mus):
            ax2 = ax1.twinx()
            ax2.plot(mus, slips, "s--", color="#1b9e77", linewidth=2.0, label="Max Slip Angle (deg) @ 1.35 m/s")
            ax2.set_ylabel("Max Slip Angle (deg)", color="#1b9e77")

        plt.title("Phase 3 P3-1: Tire-Road Friction mu vs Braking Distance & Cornering Slip")
        fig.tight_layout()
        fig.savefig(out_path)
        plt.close(fig)
        return
    except ImportError:
        pass

    Image.new("RGB", (600, 360), (255, 255, 255)).save(out_path)


def main() -> None:
    parser = argparse.ArgumentParser(description="Evaluate P3-1 dynamic bicycle and wet-road friction DR.")
    parser.add_argument("--launch-ue", action="store_true")
    parser.add_argument("--address", default="127.0.0.1:50071")
    parser.add_argument("--port", type=int, default=50071)
    args = parser.parse_args()

    out_dir = REPO_ROOT / "results" / "p3"
    out_dir.mkdir(parents=True, exist_ok=True)
    det = make_yolo_detector(DEFAULT_WEIGHTS, conf_thresh=0.35, device="cpu") if DEFAULT_WEIGHTS.exists() else (lambda _x: [])

    brake_rows: list[dict[str, Any]] = []
    corner_rows: list[dict[str, Any]] = []

    ctx = launch_ue_lockstep(port=args.port, log_name="MiniCarWetRoad.log") if args.launch_ue else nullcontext(args.address)
    with ctx as addr:
        client = TwinLockstepClient(address=addr, timeout=20.0)
        client.wait_until_ready(timeout=60.0)

        kin_brake = _measure_braking_distance(client, 0.90, use_dynamic=False)
        corner_rows.append(_eval_friction_lap(client, det, 0.90, use_dynamic=False, cruise_speed=1.35, track="ring"))

        for mu in DEFAULT_MUS:
            bdist = _measure_braking_distance(client, mu, use_dynamic=True)
            brake_rows.append({"mu": mu, "use_dynamic": True, "kinematic_ref_m": round(kin_brake, 4), "braking_dist_m": round(bdist, 4)})
            corner_rows.append(_eval_friction_lap(client, det, mu, use_dynamic=True, cruise_speed=0.65, track="chicane"))
            corner_rows.append(_eval_friction_lap(client, det, mu, use_dynamic=True, cruise_speed=1.35, track="ring"))

    payload = {"braking_1_4_mps": brake_rows, "cornering": corner_rows}
    (out_dir / "wet_road_friction.json").write_text(json.dumps(payload, indent=2), encoding="utf-8")
    _save_friction_chart(brake_rows, corner_rows, REPO_ROOT / "docs" / "images" / "p3_friction_stability.png")

    md = [
        "# Phase 3 P3-1: Dynamic Bicycle & Road Friction DR Evaluation",
        "",
        "## 1.40 m/s Emergency Braking Stopping Distance (Dynamic vs Kinematic)",
        "",
        "| Model / Friction mu | Stopping Distance (m) | Kinematic Ref (m) |",
        "|---|---:|---:|",
    ]
    for r in brake_rows:
        md.append(f"| `dynamic mu={r['mu']:.2f}` | {r['braking_dist_m']:.4f} | {r['kinematic_ref_m']:.4f} |")

    md.extend(
        [
            "",
            "## Closed-Loop Cornering Stability Across `mu` (`chicane` @ 0.65 m/s & `ring` @ 1.35 m/s)",
            "",
            "| Track | Model | Speed (m/s) | mu | Driving Score | Route Comp | Off-Track | Max Lane Err (m) | Max Slip (deg) |",
            "|---|---|---:|---:|---:|---:|---:|---:|---:|",
        ]
    )
    for r in corner_rows:
        mname = "dynamic" if r["use_dynamic"] else "kinematic"
        md.append(
            f"| `{r['track']}` | `{mname}` | {r['cruise_speed_mps']:.2f} | {r['mu']:.2f} | {r['driving_score']:.4f} | {r['route_completion']:.4f} | {r['off_track']} | {r['max_lane_error_m']:.4f} | {r['max_abs_slip_deg']:.3f} |"
        )
    (out_dir / "wet_road_summary.md").write_text("\n".join(md) + "\n", encoding="utf-8")
    print(json.dumps(payload, indent=2), flush=True)


if __name__ == "__main__":
    main()
