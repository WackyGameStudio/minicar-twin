"""Privileged track-frame + 2D LiDAR expert controller for BC/DAgger supervision."""

from __future__ import annotations

import math

import numpy as np

from minicar_twin.drive.agent import MiniCarPerceptionAgent
from minicar_twin.track.geometry import Road, wrap_angle


class PrivilegedExpert:
    """Geometric Pure Pursuit expert using ground-truth Road projection + LiDAR AEB shield."""

    def __init__(
        self,
        road: Road,
        *,
        target_lateral: float = -0.20,
        lookahead_m: float = 0.65,
        cruise_speed: float = 0.65,
        slow_speed: float = 0.35,
        wheelbase_m: float = 0.26,
        max_steer_rad: float = 0.45,
    ) -> None:
        self.road = road
        self.target_lateral = target_lateral
        self.lookahead_m = lookahead_m
        self.cruise_speed = cruise_speed
        self.slow_speed = slow_speed
        self.wheelbase_m = wheelbase_m
        self.max_steer_rad = max_steer_rad

    def act(
        self,
        *,
        x: float,
        y: float,
        yaw: float,
        scan_ranges: np.ndarray | None = None,
        rng: np.random.Generator | None = None,
        steer_noise_std: float = 0.0,
    ) -> tuple[float, float, str]:
        """Compute privileged clean (speed_mps, steer_rad, mode) at state (x, y, yaw)."""
        proj = self.road.project(np.array([x], dtype=np.float64), np.array([y], dtype=np.float64))
        s_now = float(proj.s[0])
        tgt_pose = self.road.pose_at(self.road.wrap(s_now + self.lookahead_m)).offset(self.target_lateral)

        dx = tgt_pose.x - x
        dy = tgt_pose.y - y
        cy, sy = math.cos(yaw), math.sin(yaw)
        lx = cy * dx + sy * dy
        ly = -sy * dx + cy * dy
        ld2 = max(1e-4, lx * lx + ly * ly)
        steer = math.atan2(2.0 * self.wheelbase_m * ly, ld2)
        if rng is not None and steer_noise_std > 0.0:
            steer += float(rng.normal(0.0, steer_noise_std))
        steer = float(np.clip(steer, -self.max_steer_rad, self.max_steer_rad))

        speed = self.slow_speed if abs(steer) > 0.25 else self.cruise_speed
        mode = "EXPERT_CRUISE"

        front_dist = MiniCarPerceptionAgent.front_lidar_distance(scan_ranges, steer_rad=steer)
        if front_dist is not None:
            if front_dist < 0.72:
                return 0.0, 0.0, "EXPERT_AEB"
            if front_dist < 1.35:
                alpha = (front_dist - 0.72) / (1.35 - 0.72)
                follow_cap = 0.15 + alpha * max(0.0, self.cruise_speed - 0.15)
                if speed > follow_cap:
                    speed = follow_cap
                    mode = "EXPERT_FOLLOW"

        return float(speed), float(steer), mode
