"""Closed-loop 24-scenario V&V suite + control latency stress sweep + ASAM export."""

from __future__ import annotations

import argparse
from collections import deque
from contextlib import nullcontext
from dataclasses import replace
import json
from pathlib import Path
from typing import Any

import numpy as np
from PIL import Image, ImageDraw

from minicar_twin.datagen.sensor_effects import apply_camera_degradation
from minicar_twin.drive.agent import MiniCarPerceptionAgent
from minicar_twin.drive.run_e4 import DEFAULT_WEIGHTS, make_yolo_detector
from minicar_twin.paths import REPO_ROOT
from minicar_twin.track import load_layout
from minicar_twin.ue_runner import launch_ue_lockstep
from minicar_twin.vv.asam_export import export_opendrive, export_openscenario
from minicar_twin.vv.scenarios import ScenarioSpec, build_vv_scenarios
from twin_common.lockstep import TwinLockstepClient, unpack_scan_ranges


class ControlLatencyBuffer:
    """Fixed-delay FIFO actuator buffer modeling end-to-end control latency."""

    def __init__(self, latency_ms: int, dt: float = 0.05) -> None:
        self.delay_steps = max(0, round(float(latency_ms) / max(1e-6, float(dt) * 1000.0)))
        self._queue: deque[tuple[float, float]] = deque([(0.0, 0.0)] * self.delay_steps)

    def push_and_pop(self, speed_mps: float, steer_rad: float) -> tuple[float, float]:
        cmd = (float(speed_mps), float(steer_rad))
        if self.delay_steps <= 0:
            return cmd
        self._queue.append(cmd)
        return self._queue.popleft()


def _parse_metrics(metrics_json: str) -> dict[str, Any]:
    if not metrics_json:
        return {}
    try:
        parsed = json.loads(metrics_json)
        return parsed if isinstance(parsed, dict) else {}
    except json.JSONDecodeError:
        return {}


def export_asam_artifacts(scenarios: list[ScenarioSpec], out_dir: Path) -> list[str]:
    """Export ASAM OpenDRIVE (.xodr) for ring/chicane and OpenSCENARIO (.xosc) samples."""
    out_dir.mkdir(parents=True, exist_ok=True)
    exported: list[str] = []
    for track in ("ring", "chicane"):
        layout = load_layout(REPO_ROOT / "tracks" / "layouts" / f"{track}.json")
        xodr_path = export_opendrive(layout, out_dir / f"{track}.xodr")
        exported.append(str(xodr_path.relative_to(REPO_ROOT)))

    seen_categories: set[str] = set()
    for spec in scenarios:
        if spec.category in ("lead_brake", "pedestrian_cross", "cut_in") and (spec.track, spec.category) not in seen_categories:
            seen_categories.add((spec.track, spec.category))
            xosc_path = export_openscenario(spec, out_dir / f"{spec.scenario_id}.xosc", opendrive_rel=f"{spec.track}.xodr")
            exported.append(str(xosc_path.relative_to(REPO_ROOT)))
    return exported


def run_scenario(
    client: TwinLockstepClient,
    spec: ScenarioSpec,
    detector: Any,
    *,
    dt: float = 0.05,
) -> dict[str, Any]:
    """Execute one closed-loop V&V scenario in UE5 Lockstep and compute metrics."""
    rng = np.random.default_rng(spec.seed)
    obs = client.reset_episode(
        seed=spec.seed,
        layout_id=spec.track,
        style_id=spec.style,
        traffic_light_state="cycle" if spec.category == "static_rules" else "green",
        hazard_enabled=False,
        hazard_s=0.0,
        start_s=spec.start_s,
        lateral_offset_m=-0.20,
        dr_sun_pitch_deg=spec.sun_pitch_deg,
        dr_exposure_ev=spec.exposure_ev,
        scenario_json=spec.to_ue_scenario_json(),
    )

    agent = MiniCarPerceptionAgent(detector=detector)
    latency_buf = ControlLatencyBuffer(spec.control_latency_ms, dt=dt)

    last_obs = obs
    last_metrics = _parse_metrics(getattr(obs, "metrics_json", ""))
    modes_seen: dict[str, int] = {}
    steps_run = 0
    max_lane_err = 0.0
    rgb_mean_first = float(np.frombuffer(obs.img_rgb, dtype=np.uint8).mean()) if obs.img_rgb else 0.0

    for _ in range(spec.max_steps):
        rgb = np.frombuffer(last_obs.img_rgb, dtype=np.uint8).reshape(last_obs.img_height, last_obs.img_width, 3).copy()
        if spec.fog_density > 0.0 or spec.camera_noise_std > 0.0:
            rgb = apply_camera_degradation(
                rgb,
                rng,
                noise_std=spec.camera_noise_std,
                fog_density=spec.fog_density,
            )

        scan = unpack_scan_ranges(last_obs) if getattr(last_obs, "scan_count", 0) > 0 else None
        decision = agent.step(rgb, dt=dt, scan_ranges=scan)
        modes_seen[decision.mode] = modes_seen.get(decision.mode, 0) + 1

        cmd_speed, cmd_steer = latency_buf.push_and_pop(decision.speed_mps, decision.steer_rad)
        last_obs = client.step_and_observe(
            speed_mps=cmd_speed,
            steer_rad=cmd_steer,
            num_steps=10,
            capture_camera=True,
            capture_scan=True,
        )
        steps_run += 1
        max_lane_err = max(max_lane_err, abs(float(getattr(last_obs, "lateral_offset_m", -0.20)) - (-0.20)))
        last_metrics = _parse_metrics(getattr(last_obs, "metrics_json", ""))

        route_comp = float(last_metrics.get("route_completion", 0.0))
        collisions = int(bool(getattr(last_obs, "collision", False)))
        off_road = int(bool(getattr(last_obs, "off_track", False)))
        if route_comp >= 0.9999 or collisions > 0 or off_road > 0:
            break

    collisions = int(bool(getattr(last_obs, "collision", False)))
    off_road = int(bool(getattr(last_obs, "off_track", False)))
    stop_misses = int(bool(getattr(last_obs, "stop_sign_violation", False)))
    red_violations = int(bool(getattr(last_obs, "red_light_violation", False)))
    driving_score = float(last_metrics.get("driving_score", 0.0))
    route_completion = float(last_metrics.get("route_completion", 0.0))
    infraction_penalty = float(last_metrics.get("infraction_penalty", 1.0))
    min_clearance = float(last_metrics.get("min_clearance_m", 99.0))
    min_ttc = float(last_metrics.get("min_ttc_s", 99.0))
    max_abs_jerk = float(last_metrics.get("max_abs_jerk", 0.0))
    rms_lat_accel = float(last_metrics.get("rms_lat_accel_mps2", 0.0))

    passed = (collisions == 0) and (off_road == 0) and (driving_score >= 0.70)
    return {
        "scenario_id": spec.scenario_id,
        "track": spec.track,
        "style": spec.style,
        "category": spec.category,
        "seed": spec.seed,
        "control_latency_ms": spec.control_latency_ms,
        "fog_density": spec.fog_density,
        "camera_noise_std": spec.camera_noise_std,
        "lidar_noise_std": spec.lidar_noise_std,
        "lidar_dropout": spec.lidar_dropout,
        "steps": steps_run,
        "distance_m": round(float(getattr(last_obs, "progress_m", 0.0)), 3),
        "max_lane_error_m": round(max_lane_err, 4),
        "rgb_mean_u8": round(rgb_mean_first, 2),
        "collisions": collisions,
        "off_road": off_road,
        "stop_sign_misses": stop_misses,
        "red_light_violations": red_violations,
        "route_completion": round(route_completion, 4),
        "infraction_penalty": round(infraction_penalty, 4),
        "driving_score": round(driving_score, 4),
        "min_clearance_m": round(min_clearance, 4),
        "min_ttc_s": round(min_ttc, 4),
        "max_abs_jerk": round(max_abs_jerk, 3),
        "rms_lat_accel_mps2": round(rms_lat_accel, 3),
        "modes": modes_seen,
        "passed": bool(passed),
    }


def _render_latency_chart(latency_rows: list[dict[str, Any]], out_path: Path) -> None:
    out_path.parent.mkdir(parents=True, exist_ok=True)
    by_lat: dict[int, list[dict[str, Any]]] = {}
    for row in latency_rows:
        by_lat.setdefault(int(row["control_latency_ms"]), []).append(row)

    lats = sorted(by_lat.keys())
    scores = [float(np.mean([r["driving_score"] for r in by_lat[lat]])) for lat in lats]
    lanes = [float(np.mean([r["max_lane_error_m"] for r in by_lat[lat]])) for lat in lats]

    try:
        import matplotlib

        matplotlib.use("Agg")
        import matplotlib.pyplot as plt

        fig, ax1 = plt.subplots(figsize=(7.2, 4.2), dpi=140)
        ax1.plot(lats, scores, marker="o", linewidth=2.2, color="#1f77b4", label="Mean Driving Score")
        ax1.set_xlabel("Control Latency (ms)")
        ax1.set_ylabel("Driving Score [0..1]", color="#1f77b4")
        ax1.set_ylim(0.0, 1.08)
        ax1.grid(True, linestyle="--", alpha=0.4)

        ax2 = ax1.twinx()
        ax2.plot(lats, lanes, marker="s", linewidth=2.0, linestyle="--", color="#d62728", label="Mean Max Lane Error (m)")
        ax2.set_ylabel("Max Lane Error (m)", color="#d62728")
        ax2.set_ylim(0.0, max(0.25, max(lanes) * 1.25))

        plt.title("Phase 1 V&V: Control Latency vs Driving Score & Lane Error")
        fig.tight_layout()
        fig.savefig(out_path)
        plt.close(fig)
        return
    except ImportError:
        pass

    # Pure Pillow fallback when matplotlib is absent
    img = Image.new("RGB", (640, 360), (248, 250, 252))
    draw = ImageDraw.Draw(img)
    draw.rectangle([50, 30, 590, 310], outline=(60, 70, 80), width=2)
    if lats:
        max_lat = max(max(lats), 1)
        pts = [
            (
                int(50 + (lat / max_lat) * 540),
                int(310 - np.clip(score, 0.0, 1.0) * 280),
            )
            for lat, score in zip(lats, scores)
        ]
        if len(pts) >= 2:
            draw.line(pts, fill=(31, 119, 180), width=3)
        for px, py in pts:
            draw.ellipse([px - 4, py - 4, px + 4, py + 4], fill=(31, 119, 180))
    img.save(out_path)


def main() -> None:
    parser = argparse.ArgumentParser(description="Run Phase 1 closed-loop 24-scenario V&V suite.")
    parser.add_argument("--launch-ue", action="store_true", help="Launch headless UnrealEditor Lockstep server.")
    parser.add_argument("--address", default="127.0.0.1:50071", help="Existing TwinBridge gRPC address.")
    parser.add_argument("--port", type=int, default=50071, help="Port when --launch-ue is used.")
    parser.add_argument("--weights", type=Path, default=DEFAULT_WEIGHTS, help="YOLO weights path.")
    parser.add_argument("--device", default="auto", help="YOLO inference device ('auto', 'cuda:0', 'cpu').")
    parser.add_argument("--categories", nargs="*", default=None, help="Optional category filter.")
    parser.add_argument("--tracks", nargs="*", default=None, help="Optional track filter ('ring', 'chicane').")
    parser.add_argument("--limit", type=int, default=0, help="Optional max scenarios for smoke test.")
    parser.add_argument("--skip-latency-sweep", action="store_true", help="Skip 0/50/100/150ms sweep.")
    args = parser.parse_args()

    all_scenarios = build_vv_scenarios()
    scenarios = list(all_scenarios)
    if args.categories:
        allowed = set(args.categories)
        scenarios = [s for s in scenarios if s.category in allowed]
    if args.tracks:
        allowed_tracks = set(args.tracks)
        scenarios = [s for s in scenarios if s.track in allowed_tracks]
    if args.limit > 0:
        scenarios = scenarios[: args.limit]

    asam_files = export_asam_artifacts(all_scenarios, REPO_ROOT / "results" / "asam")
    detector = make_yolo_detector(args.weights, conf_thresh=0.35, device=args.device)

    results: list[dict[str, Any]] = []
    latency_rows: list[dict[str, Any]] = []

    ctx = launch_ue_lockstep(port=args.port, log_name="MiniCarVV.log") if args.launch_ue else nullcontext(args.address)
    with ctx as addr:
        client = TwinLockstepClient(address=addr, timeout=25.0)
        client.wait_until_ready(timeout=60.0)

        for spec in scenarios:
            res = run_scenario(client, spec, detector)
            results.append(res)
            status = "PASS" if res["passed"] else "FAIL"
            print(
                f"[{status}] {res['scenario_id']}: score={res['driving_score']:.3f}, "
                f"comp={res['route_completion']:.2f}, col={res['collisions']}, "
                f"clear={res['min_clearance_m']:.2f}m, ttc={res['min_ttc_s']:.2f}s"
            )

        if not args.skip_latency_sweep:
            sweep_bases = [
                s for s in all_scenarios
                if s.track == "chicane" and s.category in ("static_rules", "lead_brake")
            ]
            # Pick 1 representative per selected category on chicane
            picked: list[ScenarioSpec] = []
            seen_cat: set[str] = set()
            for s in sweep_bases:
                if s.category not in seen_cat:
                    seen_cat.add(s.category)
                    picked.append(s)
            for lat_ms in (0, 50, 100, 150):
                for base in picked:
                    lat_spec = replace(
                        base,
                        scenario_id=f"{base.scenario_id}_lat{lat_ms}",
                        control_latency_ms=lat_ms,
                    )
                    lres = run_scenario(client, lat_spec, detector)
                    latency_rows.append(lres)
                    print(
                        f"[LAT={lat_ms:3d}ms] {lres['category']}: score={lres['driving_score']:.3f}, "
                        f"lane_err={lres['max_lane_error_m']:.4f}m, col={lres['collisions']}"
                    )

    out_dir = REPO_ROOT / "results" / "vv"
    out_dir.mkdir(parents=True, exist_ok=True)
    summary = {
        "total": len(results),
        "passed": sum(1 for r in results if r["passed"]),
        "asam_exported": asam_files,
        "scenarios": results,
        "latency_sweep": latency_rows,
    }
    (out_dir / "vv_results.json").write_text(json.dumps(summary, indent=2), encoding="utf-8")

    if latency_rows:
        _render_latency_chart(latency_rows, REPO_ROOT / "docs" / "images" / "vv_latency_curve.png")

    md = [
        "# Phase 1 Closed-Loop V&V Report",
        "",
        f"- **Scenarios:** {summary['passed']} / {summary['total']} PASS (criterion: `collisions == 0 && off_road == 0 && driving_score >= 0.70`)",
        f"- **ASAM Artifacts Exported:** {len(asam_files)} files (`results/asam/*.xodr`, `*.xosc`)",
        "",
        "## Summary by Category",
        "",
        "| Category | Total | Pass | Mean Score | Collisions | Min Clear (m) | Min TTC (s) | Max Abs Jerk |",
        "|---|---:|---:|---:|---:|---:|---:|---:|",
    ]
    cats = []
    for r in results:
        if r["category"] not in cats:
            cats.append(r["category"])
    for cat in cats:
        rows = [r for r in results if r["category"] == cat]
        n_pass = sum(1 for r in rows if r["passed"])
        mean_sc = float(np.mean([r["driving_score"] for r in rows]))
        cols = sum(int(r["collisions"]) for r in rows)
        min_cl = min(float(r["min_clearance_m"]) for r in rows)
        min_ttc = min(float(r["min_ttc_s"]) for r in rows)
        max_jk = max(float(r["max_abs_jerk"]) for r in rows)
        md.append(
            f"| `{cat}` | {len(rows)} | {n_pass} | {mean_sc:.3f} | {cols} | {min_cl:.3f} | {min_ttc:.3f} | {max_jk:.2f} |"
        )

    if latency_rows:
        md.extend(
            [
                "",
                "## Control Latency Stress Sweep (`chicane`, `holdout`)",
                "",
                "| Latency (ms) | Mean Driving Score | Mean Max Lane Err (m) | Collisions | Mean Max Jerk |",
                "|---:|---:|---:|---:|---:|",
            ]
        )
        for lat_ms in (0, 50, 100, 150):
            lrows = [r for r in latency_rows if int(r["control_latency_ms"]) == lat_ms]
            if not lrows:
                continue
            md.append(
                f"| {lat_ms} | {np.mean([r['driving_score'] for r in lrows]):.3f} | "
                f"{np.mean([r['max_lane_error_m'] for r in lrows]):.4f} | "
                f"{sum(int(r['collisions']) for r in lrows)} | "
                f"{np.mean([r['max_abs_jerk'] for r in lrows]):.2f} |"
            )

    (out_dir / "report.md").write_text("\n".join(md) + "\n", encoding="utf-8")
    print(f"V&V complete: {summary['passed']}/{summary['total']} PASS -> {out_dir / 'report.md'}")


if __name__ == "__main__":
    main()
