"""Closed-loop vision + YOLO perception agent for MiniCarTwin Lockstep evaluation."""

from __future__ import annotations

from dataclasses import dataclass
import math
from typing import Callable, Sequence

import numpy as np

from minicar_twin.datagen.projector import YoloBox
from minicar_twin.drive.lane_cv import LaneEstimate, estimate_lane_steering

# Physical sign_stop height (z_max - z_min = 0.448 - 0.272 = 0.176 m) and camera intrinsics
_STOP_SIGN_HEIGHT_M = 0.176
_CAMERA_FY_PX = 320.0
_CAMERA_MOUNT_X_M = 0.34


@dataclass(frozen=True)
class Detection:
    class_name: str
    conf: float
    xc: float
    yc: float
    w: float
    h: float

    @classmethod
    def from_yolo_box(cls, b: YoloBox, conf: float = 1.0) -> Detection:
        return cls(
            class_name=b.class_name,
            conf=conf,
            xc=b.xc,
            yc=b.yc,
            w=b.w,
            h=b.h,
        )


@dataclass
class AgentDecision:
    speed_mps: float
    steer_rad: float
    mode: str
    lane: LaneEstimate
    detections: list[Detection]


class MiniCarPerceptionAgent:
    """BEV Pure-Pursuit lane follower + traffic-light / stop-sign / hazard FSM controller."""

    def __init__(
        self,
        detector: Callable[[np.ndarray], Sequence[Detection]],
        *,
        cruise_speed: float = 0.65,
        slow_speed: float = 0.35,
    ) -> None:
        self.detector = detector
        self.cruise_speed = cruise_speed
        self.slow_speed = slow_speed
        self.prev_steer = 0.0
        self.prev_lane_y: float | None = None
        self.last_speed = 0.0
        self.stop_sign_dwell = 0.0
        self.stop_sign_cooldown = 0.0
        self.in_stop_dwell = False
        self.stop_sign_armed = False
        self.stop_armed_dist_m = 99.0
        self.stop_armed_timer = 0.0
        self.holding_red = False
        self.hazard_stopped = False
        self.hazard_clear_timer = 0.0

    def reset(self) -> None:
        self.prev_steer = 0.0
        self.prev_lane_y = None
        self.last_speed = 0.0
        self.stop_sign_dwell = 0.0
        self.stop_sign_cooldown = 0.0
        self.in_stop_dwell = False
        self.stop_sign_armed = False
        self.stop_armed_dist_m = 99.0
        self.stop_armed_timer = 0.0
        self.holding_red = False
        self.hazard_stopped = False
        self.hazard_clear_timer = 0.0

    def _finish(self, speed: float, steer: float, mode: str, lane: LaneEstimate, dets: list[Detection]) -> AgentDecision:
        self.last_speed = speed
        return AgentDecision(speed, steer, mode, lane, dets)

    @staticmethod
    def front_lidar_distance(
        scan_ranges: np.ndarray | None,
        angle_min_deg: float = -135.0,
        angle_inc_deg: float = 1.5,
        steer_rad: float = 0.0,
        corridor_half_width_m: float = 0.16,
        mount_x_m: float = 0.28,
        wheelbase_m: float = 0.26,
    ) -> float | None:
        """Minimum finite 2D LiDAR distance along the curvature-warped ego corridor."""
        if scan_ranges is None:
            return None
        ranges = np.asarray(scan_ranges, dtype=np.float32)
        if ranges.size == 0:
            return None
        angles_deg = angle_min_deg + np.arange(ranges.size, dtype=np.float64) * angle_inc_deg
        mask = np.isfinite(ranges) & (ranges > 0.05) & (np.abs(angles_deg) <= 60.0)
        if not np.any(mask):
            return None

        r = ranges[mask].astype(np.float64)
        a = np.deg2rad(angles_deg[mask])
        px = mount_x_m + r * np.cos(a)
        py = r * np.sin(a)

        kappa = math.tan(float(steer_rad)) / max(1e-3, wheelbase_m)
        if abs(kappa) < 1e-3:
            s_arc = px - mount_x_m
            d_arc = py
        else:
            radius = 1.0 / kappa
            abs_r = abs(radius)
            sgn = 1.0 if radius > 0.0 else -1.0
            r_pt = np.hypot(px, py - radius)
            d_arc = sgn * (abs_r - r_pt)
            theta = np.arctan2(px, np.maximum(1e-6, abs_r - sgn * py))
            s_arc = abs_r * theta - mount_x_m

        corridor = (s_arc >= 0.05) & (np.abs(d_arc) <= corridor_half_width_m)
        if not np.any(corridor):
            return None
        return float(np.min(s_arc[corridor]))

    def _finish_with_lidar(
        self,
        speed: float,
        steer: float,
        mode: str,
        lane: LaneEstimate,
        dets: list[Detection],
        front_dist_m: float | None,
    ) -> AgentDecision:
        if front_dist_m is not None and speed > 0.0:
            if front_dist_m < 0.72:
                return self._finish(0.0, 0.0, "LIDAR_AEB", lane, dets)
            if front_dist_m < 1.35:
                alpha = (front_dist_m - 0.72) / (1.35 - 0.72)
                follow_cap = 0.15 + alpha * max(0.0, self.cruise_speed - 0.15)
                if speed > follow_cap:
                    return self._finish(follow_cap, steer, "LIDAR_FOLLOW", lane, dets)
        return self._finish(speed, steer, mode, lane, dets)

    def step(
        self,
        rgb: np.ndarray,
        dt: float,
        scan_ranges: np.ndarray | None = None,
        scan_angle_min_deg: float = -135.0,
        scan_angle_inc_deg: float = 1.5,
    ) -> AgentDecision:
        img_h = float(rgb.shape[0])
        lane = estimate_lane_steering(rgb, prev_lane_y=self.prev_lane_y)
        if lane.found:
            self.prev_lane_y = lane.target_y_m
            steer = 0.72 * lane.steer_rad + 0.28 * self.prev_steer
            self.prev_steer = steer
        else:
            steer = 0.85 * self.prev_steer

        front_dist_m = self.front_lidar_distance(
            scan_ranges,
            scan_angle_min_deg,
            scan_angle_inc_deg,
            steer_rad=steer,
        )

        dets = list(self.detector(rgb))
        self.stop_sign_cooldown = max(0.0, self.stop_sign_cooldown - dt)

        # Evaluate active hazard near/in ego lane (wider xc window for tight curves + release debounce)
        hazards = [
            d
            for d in dets
            if d.class_name == "hazard"
            and d.conf >= 0.35
            and 0.12 <= d.xc <= 0.88
            and (d.yc + 0.5 * d.h) >= 0.48
            and d.h >= 0.065
        ]
        if hazards or self.hazard_stopped:
            if hazards:
                self.hazard_stopped = True
                self.hazard_clear_timer = 0.0
                return self._finish(0.0, 0.0, "HAZARD_STOP", lane, dets)
            self.hazard_clear_timer += dt
            if self.hazard_clear_timer < 0.40:
                return self._finish(0.0, 0.0, "HAZARD_STOP", lane, dets)
            self.hazard_stopped = False
            self.hazard_clear_timer = 0.0

        # Evaluate traffic lights (right-hand road side xc >= 0.30)
        red_lights = [
            d for d in dets if d.class_name == "traffic_light_red" and d.conf >= 0.45 and d.xc >= 0.30
        ]
        green_lights = [
            d for d in dets if d.class_name == "traffic_light_green" and d.conf >= 0.40 and d.xc >= 0.30
        ]

        if green_lights and not red_lights:
            self.holding_red = False

        if red_lights:
            biggest_red = max(red_lights, key=lambda d: d.h)
            if biggest_red.h >= 0.080 or self.holding_red:
                self.holding_red = True
                return self._finish(0.0, 0.0, "RED_LIGHT_WAIT", lane, dets)

        if self.holding_red:
            return self._finish(0.0, 0.0, "RED_LIGHT_WAIT", lane, dets)

        # Evaluate stop sign dwell state machine (monocular distance + BEV stop-line + FOV-clip arming)
        if self.in_stop_dwell:
            self.stop_sign_dwell += dt
            if self.stop_sign_dwell >= 0.60:
                self.in_stop_dwell = False
                self.stop_sign_armed = False
                self.stop_armed_dist_m = 99.0
                self.stop_sign_cooldown = 5.0
                return self._finish_with_lidar(self.cruise_speed, steer, "STOP_SIGN_GO", lane, dets, front_dist_m)
            return self._finish(0.0, 0.0, "STOP_SIGN_DWELL", lane, dets)

        stop_signs = [
            d for d in dets if d.class_name == "sign_stop" and d.conf >= 0.45 and d.xc >= 0.35
        ]
        if stop_signs and self.stop_sign_cooldown <= 0.0:
            biggest_stop = max(stop_signs, key=lambda d: d.h)
            d_cam_m = (_CAMERA_FY_PX * _STOP_SIGN_HEIGHT_M) / max(1e-4, biggest_stop.h * img_h)
            d_rear_m = d_cam_m + _CAMERA_MOUNT_X_M

            if biggest_stop.h >= 0.065:
                self.stop_sign_armed = True
                self.stop_armed_timer = 0.0
                self.stop_armed_dist_m = min(self.stop_armed_dist_m, d_rear_m)

            # Referee accepts SignedDelta in [-1.50, +0.18] m; dwell once d_cam <= 0.72 m (h >= 0.163) or BEV stop line <= 0.85 m
            stop_line_close = lane.stop_line_x_m is not None and lane.stop_line_x_m <= 0.85
            if d_cam_m <= 0.72 or stop_line_close:
                self.in_stop_dwell = True
                self.stop_sign_armed = False
                self.stop_sign_dwell = 0.0
                return self._finish(0.0, 0.0, "STOP_SIGN_DWELL", lane, dets)
            if biggest_stop.h >= 0.075:
                return self._finish_with_lidar(self.slow_speed, steer, "STOP_SIGN_APPROACH", lane, dets, front_dist_m)

        elif self.stop_sign_armed and self.stop_sign_cooldown <= 0.0:
            # Sign clipped above upper camera FOV during final approach: dead-reckon & watch BEV stop line
            self.stop_armed_dist_m -= max(0.0, self.last_speed) * dt
            self.stop_armed_timer += dt
            stop_line_close = lane.stop_line_x_m is not None and lane.stop_line_x_m <= 0.85
            if stop_line_close or self.stop_armed_dist_m <= 1.05:
                self.in_stop_dwell = True
                self.stop_sign_armed = False
                self.stop_sign_dwell = 0.0
                return self._finish(0.0, 0.0, "STOP_SIGN_DWELL", lane, dets)
            if self.stop_armed_timer > 4.5:
                self.stop_sign_armed = False
                self.stop_armed_dist_m = 99.0
            else:
                return self._finish_with_lidar(self.slow_speed, steer, "STOP_SIGN_APPROACH", lane, dets, front_dist_m)

        # Slow slightly in tight curves
        speed = self.slow_speed if abs(steer) > 0.25 else self.cruise_speed
        return self._finish_with_lidar(speed, steer, "CRUISE", lane, dets, front_dist_m)
