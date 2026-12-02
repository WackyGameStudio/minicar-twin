"""Collect privileged-expert demonstrations (RGB 60x80 + 36-ray LiDAR + speed/steer) on `ring`."""

from __future__ import annotations

import argparse
from contextlib import nullcontext
import json
from pathlib import Path
from typing import Any

import numpy as np

from minicar_twin.il.expert import PrivilegedExpert
from minicar_twin.il.policy import actions_to_targets, build_il_vec, preprocess_rgb_for_policy
from minicar_twin.paths import DATA_DIR, LAYOUTS_DIR
from minicar_twin.rl.gym_env import build_ue_scenario_json
from minicar_twin.track import load_layout
from minicar_twin.ue_runner import launch_ue_lockstep
from twin_common.lockstep import TwinLockstepClient, unpack_scan_ranges


def collect_expert_episodes(
    client: TwinLockstepClient,
    *,
    episodes: int = 12,
    steps_per_episode: int = 220,
    seed: int = 42,
) -> tuple[np.ndarray, np.ndarray, np.ndarray, dict[str, Any]]:
    """Run privileged geometric + LiDAR expert on `ring` (default & train_dr) and return numpy arrays."""
    layout = load_layout(LAYOUTS_DIR / "ring.json")
    road = layout.road("main").road
    expert = PrivilegedExpert(road)
    rng = np.random.default_rng(seed)

    scen_modes = ("static", "lead_brake", "pedestrian_cross", "cut_in")
    rgbs: list[np.ndarray] = []
    vecs: list[np.ndarray] = []
    acts: list[np.ndarray] = []
    stats = {"episodes": episodes, "collisions": 0, "off_track": 0}

    for ep in range(episodes):
        ep_seed = seed + ep * 37
        style = "train_dr" if (ep % 2 == 1) else "default"
        smode = scen_modes[ep % len(scen_modes)]
        start_s = float(rng.uniform(0.0, road.length))
        # Narrow clean expert starts (+/- 0.03 m) so Pure BC exposes covariate shift off-center
        lat_off = float(rng.uniform(-0.23, -0.17))
        yaw_off = float(rng.uniform(-0.04, 0.04))
        scen_json = build_ue_scenario_json(smode, ep_seed, target_distance_m=12.0, start_s=start_s, road_length=road.length)

        obs = client.reset_episode(
            seed=ep_seed,
            layout_id="ring",
            style_id=style,
            traffic_light_state="green",
            hazard_enabled=False,
            start_s=start_s,
            lateral_offset_m=lat_off,
            yaw_offset_rad=yaw_off,
            dr_sun_pitch_deg=float(rng.uniform(-68.0, -32.0)),
            dr_sun_yaw_deg=float(rng.uniform(0.0, 360.0)),
            dr_exposure_ev=float(rng.uniform(11.8, 13.2)),
            dr_cam_pitch_deg=float(rng.uniform(18.0, 22.0)),
            scenario_json=scen_json,
        )
        prev_steer = 0.0

        for _ in range(steps_per_episode):
            rgb = np.frombuffer(obs.img_rgb, dtype=np.uint8).reshape(obs.img_height, obs.img_width, 3)
            scan = np.asarray(unpack_scan_ranges(obs), dtype=np.float32) if obs.scan_count > 0 else None
            spd, str_rad, _mode = expert.act(x=obs.x, y=obs.y, yaw=obs.yaw, scan_ranges=scan)

            rgbs.append((preprocess_rgb_for_policy(rgb) * 255.0).round().astype(np.uint8).transpose(1, 2, 0))
            vecs.append(build_il_vec(scan, obs.speed, prev_steer))
            acts.append(actions_to_targets(spd, str_rad))

            # Optional tiny DART-like jitter stays < 0.02 rad so pure BC remains tight on center
            exec_steer = float(np.clip(str_rad + float(rng.normal(0.0, 0.015)), -0.45, 0.45))
            obs = client.step_and_observe(
                speed_mps=spd,
                steer_rad=exec_steer,
                num_steps=10,
                capture_camera=True,
                capture_scan=True,
            )
            prev_steer = obs.steer_angle
            if obs.collision or obs.off_track:
                stats["collisions"] += int(obs.collision)
                stats["off_track"] += int(obs.off_track)
                break

    rgb_arr = np.stack(rgbs, axis=0)
    vec_arr = np.stack(vecs, axis=0)
    act_arr = np.stack(acts, axis=0)
    stats["samples"] = int(rgb_arr.shape[0])
    return rgb_arr, vec_arr, act_arr, stats


def main() -> None:
    parser = argparse.ArgumentParser(description="Collect privileged expert IL dataset via UE5 Lockstep.")
    parser.add_argument("--launch-ue", action="store_true")
    parser.add_argument("--address", default="127.0.0.1:50071")
    parser.add_argument("--port", type=int, default=50071)
    parser.add_argument("--episodes", type=int, default=12)
    parser.add_argument("--steps-per-episode", type=int, default=220)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--out", type=Path, default=DATA_DIR / "il" / "expert_ring.npz")
    args = parser.parse_args()

    ctx = launch_ue_lockstep(port=args.port, log_name="MiniCarILCollect.log") if args.launch_ue else nullcontext(args.address)
    with ctx as addr:
        client = TwinLockstepClient(address=addr, timeout=20.0)
        client.wait_until_ready(timeout=60.0)
        rgbs, vecs, acts, stats = collect_expert_episodes(
            client,
            episodes=args.episodes,
            steps_per_episode=args.steps_per_episode,
            seed=args.seed,
        )

    args.out.parent.mkdir(parents=True, exist_ok=True)
    np.savez_compressed(args.out, rgb_u8=rgbs, vec=vecs, actions=acts)
    meta_path = args.out.with_suffix(".json")
    meta_path.write_text(json.dumps(stats, indent=2), encoding="utf-8")
    print(f"Collected IL dataset: {stats} -> {args.out}", flush=True)


if __name__ == "__main__":
    main()
