"""Standard Gymnasium environment wrapping both fast Python kinematics and UE5 Lockstep."""

from __future__ import annotations

from dataclasses import dataclass
import json
import math
from typing import Any

import numpy as np
from PIL import Image

from minicar_twin.drive.agent import MiniCarPerceptionAgent
from minicar_twin.paths import LAYOUTS_DIR
from minicar_twin.track import load_layout
from minicar_twin.track.geometry import Road, wrap_angle
from twin_common.lockstep import TwinLockstepClient, unpack_scan_ranges

try:
    import gymnasium as gym
    from gymnasium import spaces
except ImportError:  # pragma: no cover
    gym = None  # type: ignore[assignment]
    spaces = None  # type: ignore[assignment]

_BASE_ENV = gym.Env if gym is not None else object

LIDAR_BINS = 36
STATE_DIM = LIDAR_BINS + 7  # 43-dim track-agnostic ego-centric observation
MAX_SPEED_MPS = 0.75
MAX_STEER_RAD = 0.45


def downsample_lidar_36(scan_ranges: np.ndarray | None, max_range: float = 6.0) -> np.ndarray:
    """Min-pool 2D LiDAR scan into 36 normalized [0, 1] angular sectors across [-135, +135] deg."""
    if scan_ranges is None or len(scan_ranges) == 0:
        return np.ones(LIDAR_BINS, dtype=np.float32)
    arr = np.asarray(scan_ranges, dtype=np.float32)
    arr = np.where(np.isfinite(arr) & (arr > 0.05), arr, float(max_range))
    arr = np.clip(arr, 0.0, float(max_range))
    edges = np.linspace(0, arr.size, LIDAR_BINS + 1, dtype=np.int32)
    bins = np.empty(LIDAR_BINS, dtype=np.float32)
    inv = 1.0 / max(1e-6, float(max_range))
    for i in range(LIDAR_BINS):
        s_i, e_i = int(edges[i]), int(edges[i + 1])
        bins[i] = float(np.min(arr[s_i:max(s_i + 1, e_i)])) * inv
    return np.clip(bins, 0.0, 1.0)


def extract_state_lidar_vec(
    *,
    x: float,
    y: float,
    yaw: float,
    speed: float,
    prev_steer: float,
    road: Road,
    scan_ranges: np.ndarray | None,
    target_lateral: float = -0.20,
) -> np.ndarray:
    """Build 43-dim ego-centric observation vector invariant to global track coordinates."""
    lidar_bins = downsample_lidar_36(scan_ranges)
    proj = road.project(np.array([x], dtype=np.float64), np.array([y], dtype=np.float64))
    lat_err = float(proj.d[0] - target_lateral)
    hdg_err = wrap_angle(float(yaw) - float(proj.heading[0]))
    lookahead_curv = float(road.segment_at(float(proj.s[0]) + 0.60).curvature)

    front_dist = MiniCarPerceptionAgent.front_lidar_distance(scan_ranges, steer_rad=prev_steer)
    front_norm = (min(3.0, front_dist) / 3.0) if front_dist is not None else 1.0

    scalar = np.array(
        [
            np.clip(lat_err / 0.40, -2.0, 2.0),
            math.sin(hdg_err),
            math.cos(hdg_err),
            np.clip(lookahead_curv, -2.0, 2.0),
            np.clip(float(speed) / 0.80, -1.0, 2.0),
            np.clip(float(prev_steer) / MAX_STEER_RAD, -1.5, 1.5),
            np.clip(front_norm, 0.0, 1.0),
        ],
        dtype=np.float32,
    )
    vec = np.concatenate([lidar_bins, scalar]).astype(np.float32)
    return np.clip(vec, -5.0, 5.0)


def compute_rl_reward(
    delta_progress: float,
    lat_err: float,
    steer_rate: float,
    accel_long: float,
    front_dist: float | None,
    collision: bool,
    off_track: bool,
    *,
    mode: str = "shaped",
) -> float:
    """Compute naive (sparse) vs shaped (lane + comfort + clearance) per-step RL reward."""
    prog = max(0.0, float(delta_progress))
    if mode == "naive":
        r = 6.0 * prog + (0.05 if prog > 0.005 else 0.0)
        if collision or off_track:
            r -= 5.0
        return float(r)
    r = 6.0 * prog + 0.14 * math.exp(-30.0 * float(lat_err) * float(lat_err))
    r -= 0.65 * abs(float(lat_err))
    r -= 0.015 * abs(float(steer_rate))
    r -= 0.008 * abs(float(accel_long))
    if front_dist is not None and front_dist < 0.95:
        r -= 0.40 * (0.95 - float(front_dist))
    if collision or off_track:
        r -= 12.0
    return float(r)


@dataclass
class _SimState:
    sim_time: float = 0.0
    x: float = 0.0
    y: float = 0.0
    yaw: float = 0.0
    speed: float = 0.0
    steer_angle: float = 0.0
    station_m: float = 0.0
    lateral_offset_m: float = -0.20
    progress_m: float = 0.0
    collision: bool = False
    off_track: bool = False
    max_abs_jerk: float = 0.0
    min_clearance_m: float = 99.0


class PythonKinematicBackend:
    """Lightweight 200 Hz bicycle + 2D raycast simulator matching TwinVehicle for offline tests & warmstart."""

    def __init__(self, track_id: str = "ring", step_hz: int = 200) -> None:
        self.track_id = track_id
        self.layout = load_layout(LAYOUTS_DIR / f"{track_id}.json")
        self.road = self.layout.road("main").road
        self.step_hz = step_hz
        self.wheelbase = 0.26
        self.max_accel = 2.0
        self.max_decel = 4.0
        self.max_steer_rate = math.radians(360.0)
        self.state = _SimState()
        self.prev_accel = 0.0
        self.npcs: list[dict[str, float]] = []
        self.rng = np.random.default_rng(42)

    def reset(
        self,
        *,
        seed: int | None = None,
        layout_id: str | None = None,
        start_s: float = 0.35,
        lateral_offset_m: float = -0.20,
        yaw_offset_rad: float = 0.0,
        scenario_mode: str = "mixed",
    ) -> tuple[_SimState, np.ndarray, np.ndarray]:
        if layout_id and layout_id != self.track_id:
            self.track_id = layout_id
            self.layout = load_layout(LAYOUTS_DIR / f"{layout_id}.json")
            self.road = self.layout.road("main").road
        if seed is not None:
            self.rng = np.random.default_rng(seed)

        p = self.road.pose_at(self.road.wrap(start_s)).offset(lateral_offset_m)
        self.state = _SimState(
            sim_time=0.0,
            x=p.x,
            y=p.y,
            yaw=wrap_angle(p.heading + yaw_offset_rad),
            speed=0.0,
            steer_angle=0.0,
            station_m=self.road.wrap(start_s),
            lateral_offset_m=lateral_offset_m,
            progress_m=0.0,
            collision=False,
            off_track=False,
        )
        self.prev_accel = 0.0

        self.npcs = []
        if scenario_mode in ("lead_brake", "mixed") or (scenario_mode == "random" and self.rng.random() < 0.65):
            lead_s = self.road.wrap(start_s + float(self.rng.uniform(2.2, 4.2)))
            self.npcs.append(
                {
                    "s": lead_s,
                    "lat": -0.20,
                    "speed": float(self.rng.uniform(0.18, 0.35)),
                    "radius": 0.19,
                }
            )
        return self.state, self._raycast_scan(), self._synthetic_rgb()

    def step(self, speed_mps: float, steer_rad: float, num_steps: int = 10) -> tuple[_SimState, np.ndarray, np.ndarray]:
        dt = 1.0 / self.step_hz
        tgt_v = float(np.clip(speed_mps, 0.0, 2.0))
        tgt_s = float(np.clip(steer_rad, -MAX_STEER_RAD, MAX_STEER_RAD))
        last_s = self.state.station_m

        for _ in range(num_steps):
            self.state.sim_time += dt
            v0 = self.state.speed
            dv = tgt_v - v0
            max_dv = (self.max_accel if dv >= 0.0 else self.max_decel) * dt
            self.state.speed = v0 + float(np.clip(dv, -max_dv, max_dv))
            accel = (self.state.speed - v0) / dt
            jerk = abs(accel - self.prev_accel) / dt
            self.state.max_abs_jerk = max(self.state.max_abs_jerk, jerk)
            self.prev_accel = accel

            ds = tgt_s - self.state.steer_angle
            max_ds = self.max_steer_rate * dt
            self.state.steer_angle += float(np.clip(ds, -max_ds, max_ds))

            self.state.x += self.state.speed * math.cos(self.state.yaw) * dt
            self.state.y += self.state.speed * math.sin(self.state.yaw) * dt
            self.state.yaw = wrap_angle(
                self.state.yaw + (self.state.speed / self.wheelbase) * math.tan(self.state.steer_angle) * dt
            )

            for npc in self.npcs:
                npc["s"] = self.road.wrap(npc["s"] + npc["speed"] * dt)
                np_pose = self.road.pose_at(npc["s"]).offset(npc["lat"])
                dist = math.hypot(np_pose.x - self.state.x, np_pose.y - self.state.y)
                clr = max(0.0, dist - (0.22 + npc["radius"]))
                self.state.min_clearance_m = min(self.state.min_clearance_m, clr)
                if dist < 0.36:
                    self.state.collision = True

        proj = self.road.project(np.array([self.state.x]), np.array([self.state.y]))
        new_s = float(proj.s[0])
        delta_s = (new_s - last_s + 0.5 * self.road.length) % self.road.length - 0.5 * self.road.length
        self.state.progress_m += delta_s
        self.state.station_m = new_s
        self.state.lateral_offset_m = float(proj.d[0])
        if abs(self.state.lateral_offset_m) > self.road.half_width + 0.08:
            self.state.off_track = True

        return self.state, self._raycast_scan(), self._synthetic_rgb()

    def _raycast_scan(self) -> np.ndarray:
        angles = np.deg2rad(-135.0 + np.arange(181, dtype=np.float64) * 1.5)
        sx = self.state.x + 0.28 * math.cos(self.state.yaw)
        sy = self.state.y + 0.28 * math.sin(self.state.yaw)
        ranges = np.full(181, 6.0, dtype=np.float32)

        hw, hh = 0.5 * self.layout.mat_size[0], 0.5 * self.layout.mat_size[1]
        for i, a in enumerate(angles):
            wx, wy = math.cos(self.state.yaw + a), math.sin(self.state.yaw + a)
            best = 6.0
            if abs(wx) > 1e-6:
                for bx in (-hw, hw):
                    t = (bx - sx) / wx
                    if 0.05 < t < best:
                        best = t
            if abs(wy) > 1e-6:
                for by in (-hh, hh):
                    t = (by - sy) / wy
                    if 0.05 < t < best:
                        best = t
            for npc in self.npcs:
                np_pose = self.road.pose_at(npc["s"]).offset(npc["lat"])
                dx, dy = np_pose.x - sx, np_pose.y - sy
                proj = dx * wx + dy * wy
                if proj > 0.0:
                    perp2 = dx * dx + dy * dy - proj * proj
                    r = npc["radius"]
                    if perp2 < r * r:
                        hit = proj - math.sqrt(max(0.0, r * r - perp2))
                        if 0.05 < hit < best:
                            best = hit
            ranges[i] = float(best)
        return ranges

    @staticmethod
    def _synthetic_rgb() -> np.ndarray:
        return np.full((60, 80, 3), 90, dtype=np.uint8)


def build_ue_scenario_json(
    scenario_mode: str,
    seed: int,
    target_distance_m: float = 12.0,
    start_s: float = 0.35,
    road_length: float = 18.28,
) -> str:
    """Build deterministic dynamic-traffic JSON payload for RL/IL episodes."""
    rng = random.Random(seed)
    npcs: list[dict[str, Any]] = []
    mode = scenario_mode
    if mode == "random":
        mode = rng.choice(["static", "lead_brake", "pedestrian_cross", "cut_in", "lead_slow"])
    if mode in ("lead_brake", "lead_slow"):
        npcs.append(
            {
                "id": "lead_car",
                "kind": "lead_vehicle",
                "s": (start_s + rng.uniform(2.2, 3.6)) % road_length,
                "lateral": -0.20,
                "speed": 0.48,
                "target_speed": 0.0 if mode == "lead_brake" else 0.22,
                "trigger_dist": 2.2,
                "brake_decel": 2.2,
            }
        )
    elif mode == "pedestrian_cross":
        npcs.append(
            {
                "id": "ped_cross",
                "kind": "pedestrian",
                "s": (start_s + rng.uniform(2.6, 3.8)) % road_length,
                "lateral_start": -0.58,
                "lateral_end": 0.45,
                "cross_speed": 0.52,
                "trigger_dist": 2.5,
            }
        )
    elif mode == "cut_in":
        npcs.append(
            {
                "id": "cutin_car",
                "kind": "cut_in_vehicle",
                "s": (start_s + rng.uniform(2.8, 4.0)) % road_length,
                "lateral_start": 0.20,
                "lateral_end": -0.20,
                "speed": 0.35,
                "target_speed": 0.20,
                "merge_duration": 1.2,
                "trigger_dist": 2.3,
                "brake_decel": 1.8,
            }
        )
    return json.dumps({"target_distance_m": target_distance_m, "deterministic_render": True, "npcs": npcs})


import random  # noqa: E402


class MiniCarGymEnv(_BASE_ENV):
    """Standard Gymnasium Env for MiniCarTwin supporting `state_lidar` (-nullrhi) and `vision_lidar`."""

    metadata = {"render_modes": ["rgb_array"], "render_fps": 20}

    def __init__(
        self,
        *,
        track_id: str = "ring",
        style_id: str = "default",
        obs_mode: str = "state_lidar",
        backend: str = "python",
        client: TwinLockstepClient | None = None,
        reward_mode: str = "shaped",
        scenario_mode: str = "mixed",
        max_steps: int = 300,
        target_distance_m: float = 12.0,
        randomize_reset: bool = True,
        mirror_prob: float = 0.0,
    ) -> None:
        if gym is None or spaces is None:
            raise ImportError("gymnasium is required for MiniCarGymEnv")
        super().__init__()
        self.track_id = track_id
        self.style_id = style_id
        self.obs_mode = obs_mode
        self.backend = backend
        self.client = client
        self.reward_mode = reward_mode
        self.scenario_mode = scenario_mode
        self.max_steps = max_steps
        self.target_distance_m = target_distance_m
        self.randomize_reset = randomize_reset
        self.mirror_prob = float(mirror_prob)

        self.layout = load_layout(LAYOUTS_DIR / f"{track_id}.json")
        self.road = self.layout.road("main").road
        self._py_backend = PythonKinematicBackend(track_id=track_id) if backend == "python" else None

        self.action_space = spaces.Box(low=-1.0, high=1.0, shape=(2,), dtype=np.float32)
        if obs_mode == "vision_lidar":
            self.observation_space = spaces.Dict(
                {
                    "image": spaces.Box(low=0, high=255, shape=(60, 80, 3), dtype=np.uint8),
                    "vec": spaces.Box(low=-5.0, high=5.0, shape=(STATE_DIM,), dtype=np.float32),
                }
            )
        else:
            self.observation_space = spaces.Box(low=-5.0, high=5.0, shape=(STATE_DIM,), dtype=np.float32)

        self._step_idx = 0
        self._ep_seed = 42
        self._mirrored = False
        self._prev_progress = 0.0
        self._prev_speed = 0.0
        self._prev_steer = 0.0
        self._last_rgb: np.ndarray | None = None

    def _mirror_vec(self, vec: np.ndarray) -> np.ndarray:
        if not self._mirrored:
            return vec
        out = vec.copy()
        out[:LIDAR_BINS] = out[:LIDAR_BINS][::-1]
        out[LIDAR_BINS + 0] = -out[LIDAR_BINS + 0]  # lat_err
        out[LIDAR_BINS + 1] = -out[LIDAR_BINS + 1]  # sin(hdg_err)
        out[LIDAR_BINS + 3] = -out[LIDAR_BINS + 3]  # lookahead_curv
        out[LIDAR_BINS + 5] = -out[LIDAR_BINS + 5]  # prev_steer
        return out

    def _action_to_cmd(self, action: np.ndarray) -> tuple[float, float]:
        a = np.asarray(action, dtype=np.float32).reshape(-1)
        speed_mps = float(np.clip(0.5 * (float(a[0]) + 1.0), 0.0, 1.0) * MAX_SPEED_MPS)
        raw_steer = -float(a[1]) if self._mirrored else float(a[1])
        steer_rad = float(np.clip(raw_steer, -1.0, 1.0) * MAX_STEER_RAD)
        return speed_mps, steer_rad

    def _format_obs(self, vec: np.ndarray, rgb: np.ndarray | None) -> np.ndarray | dict[str, np.ndarray]:
        vec = self._mirror_vec(vec)
        if self.obs_mode == "vision_lidar":
            if rgb is None:
                img_u8 = np.zeros((60, 80, 3), dtype=np.uint8)
            elif rgb.shape[:2] == (60, 80):
                img_u8 = rgb.astype(np.uint8)
            else:
                img_u8 = np.asarray(Image.fromarray(rgb, mode="RGB").resize((80, 60), Image.BILINEAR), dtype=np.uint8)
            return {"image": img_u8, "vec": vec}
        return vec

    def reset(self, *, seed: int | None = None, options: dict[str, Any] | None = None):
        super().reset(seed=seed)
        self._ep_seed = int(seed if seed is not None else self.np_random.integers(0, 100000))
        rng = random.Random(self._ep_seed)
        self._mirrored = (self.mirror_prob > 0.0) and (rng.random() < self.mirror_prob)
        self._step_idx = 0
        self._prev_progress = 0.0
        self._prev_speed = 0.0
        self._prev_steer = 0.0

        start_s = 0.35
        lat_off = -0.20
        yaw_off = 0.0
        if options:
            start_s = float(options.get("start_s", start_s))
            lat_off = float(options.get("lateral_offset_m", lat_off))
            yaw_off = float(options.get("yaw_offset_rad", yaw_off))
        elif self.randomize_reset:
            start_s = rng.uniform(0.0, max(1.0, self.road.length - 4.5))
            lat_off = rng.uniform(-0.26, -0.14)
            yaw_off = rng.uniform(-0.08, 0.08)

        if self._py_backend is not None:
            st, scan, rgb = self._py_backend.reset(
                seed=self._ep_seed,
                layout_id=self.track_id,
                start_s=start_s,
                lateral_offset_m=lat_off,
                yaw_offset_rad=yaw_off,
                scenario_mode=self.scenario_mode,
            )
            vec = extract_state_lidar_vec(
                x=st.x, y=st.y, yaw=st.yaw, speed=st.speed, prev_steer=0.0, road=self.road, scan_ranges=scan
            )
            self._last_rgb = rgb
            return self._format_obs(vec, rgb), {"backend": "python", "seed": self._ep_seed}

        assert self.client is not None, "UE5 backend requires TwinLockstepClient"
        scen_json = (
            options["scenario_json"]
            if options and "scenario_json" in options
            else build_ue_scenario_json(self.scenario_mode, self._ep_seed, self.target_distance_m, start_s, self.road.length)
        )
        obs = self.client.reset_episode(
            seed=self._ep_seed,
            layout_id=self.track_id,
            style_id=self.style_id,
            traffic_light_state="green",
            hazard_enabled=False,
            start_s=start_s,
            lateral_offset_m=lat_off,
            yaw_offset_rad=yaw_off,
            scenario_json=scen_json,
        )
        scan = np.asarray(unpack_scan_ranges(obs), dtype=np.float32) if obs.scan_count > 0 else None
        rgb = (
            np.frombuffer(obs.img_rgb, dtype=np.uint8).reshape(obs.img_height, obs.img_width, 3).copy()
            if (self.obs_mode == "vision_lidar" and obs.img_rgb)
            else None
        )
        self._last_rgb = rgb
        vec = extract_state_lidar_vec(
            x=obs.x, y=obs.y, yaw=obs.yaw, speed=obs.speed, prev_steer=0.0, road=self.road, scan_ranges=scan
        )
        return self._format_obs(vec, rgb), {"backend": "ue5", "seed": self._ep_seed}

    def step(self, action: np.ndarray):
        speed_cmd, steer_cmd = self._action_to_cmd(action)
        self._step_idx += 1
        dt = 0.05

        if self._py_backend is not None:
            st, scan, rgb = self._py_backend.step(speed_cmd, steer_cmd, num_steps=10)
            delta_prog = st.progress_m - self._prev_progress
            steer_rate = (st.steer_angle - self._prev_steer) / dt
            accel_long = (st.speed - self._prev_speed) / dt
            self._prev_progress = st.progress_m
            self._prev_speed = st.speed
            self._prev_steer = st.steer_angle
            self._last_rgb = rgb

            lat_err = st.lateral_offset_m - (-0.20)
            front_dist = MiniCarPerceptionAgent.front_lidar_distance(scan, steer_rad=st.steer_angle)
            reward = compute_rl_reward(
                delta_prog, lat_err, steer_rate, accel_long, front_dist, st.collision, st.off_track, mode=self.reward_mode
            )
            terminated = bool(st.collision or st.off_track or st.progress_m >= self.target_distance_m)
            truncated = self._step_idx >= self.max_steps and not terminated
            vec = extract_state_lidar_vec(
                x=st.x, y=st.y, yaw=st.yaw, speed=st.speed, prev_steer=st.steer_angle, road=self.road, scan_ranges=scan
            )
            info = {
                "progress_m": st.progress_m,
                "lat_err": abs(lat_err),
                "collision": st.collision,
                "off_track": st.off_track,
                "max_abs_jerk": st.max_abs_jerk,
                "driving_score": min(1.0, max(0.0, st.progress_m / max(0.1, self.target_distance_m))) * (0.5 if st.collision else (0.65 if st.off_track else 1.0)),
            }
            return self._format_obs(vec, rgb), reward, terminated, truncated, info

        assert self.client is not None
        need_cam = self.obs_mode == "vision_lidar"
        obs = self.client.step_and_observe(
            speed_mps=speed_cmd,
            steer_rad=steer_cmd,
            num_steps=10,
            capture_camera=need_cam,
            capture_scan=True,
        )
        scan = np.asarray(unpack_scan_ranges(obs), dtype=np.float32) if obs.scan_count > 0 else None
        rgb = (
            np.frombuffer(obs.img_rgb, dtype=np.uint8).reshape(obs.img_height, obs.img_width, 3).copy()
            if (need_cam and obs.img_rgb)
            else None
        )
        self._last_rgb = rgb

        delta_prog = obs.progress_m - self._prev_progress
        steer_rate = (obs.steer_angle - self._prev_steer) / dt
        accel_long = (obs.speed - self._prev_speed) / dt
        self._prev_progress = obs.progress_m
        self._prev_speed = obs.speed
        self._prev_steer = obs.steer_angle

        lat_err = obs.lateral_offset_m - (-0.20)
        front_dist = MiniCarPerceptionAgent.front_lidar_distance(scan, steer_rad=obs.steer_angle)
        reward = compute_rl_reward(
            delta_prog, lat_err, steer_rate, accel_long, front_dist, obs.collision, obs.off_track, mode=self.reward_mode
        )

        metrics: dict[str, Any] = {}
        if obs.metrics_json:
            try:
                metrics = json.loads(obs.metrics_json)
            except json.JSONDecodeError:
                metrics = {}

        route_comp = float(metrics.get("route_completion", obs.progress_m / max(0.1, self.target_distance_m)))
        terminated = bool(obs.collision or obs.off_track or route_comp >= 0.9999)
        truncated = self._step_idx >= self.max_steps and not terminated
        vec = extract_state_lidar_vec(
            x=obs.x, y=obs.y, yaw=obs.yaw, speed=obs.speed, prev_steer=obs.steer_angle, road=self.road, scan_ranges=scan
        )
        info = {
            "progress_m": obs.progress_m,
            "lat_err": abs(lat_err),
            "collision": obs.collision,
            "off_track": obs.off_track,
            "driving_score": float(metrics.get("driving_score", 0.0)),
            "route_completion": route_comp,
            "max_abs_jerk": float(metrics.get("max_abs_jerk", 0.0)),
            "min_clearance_m": float(metrics.get("min_clearance_m", 99.0)),
        }
        return self._format_obs(vec, rgb), reward, terminated, truncated, info
