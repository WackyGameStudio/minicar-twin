"""Closed-loop vision + YOLO perception agent for MiniCarTwin Lockstep evaluation."""

from __future__ import annotations

from dataclasses import dataclass
from typing import Callable, Sequence

import numpy as np

from minicar_twin.datagen.projector import YoloBox
from minicar_twin.drive.lane_cv import LaneEstimate, estimate_lane_steering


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
    """Lane-following + traffic-light / stop-sign / hazard FSM controller."""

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
        self.stop_sign_dwell = 0.0
        self.stop_sign_cooldown = 0.0
        self.in_stop_dwell = False
        self.holding_red = False
        self.hazard_stopped = False

    def reset(self) -> None:
        self.prev_steer = 0.0
        self.stop_sign_dwell = 0.0
        self.stop_sign_cooldown = 0.0
        self.in_stop_dwell = False
        self.holding_red = False
        self.hazard_stopped = False

    def step(self, rgb: np.ndarray, dt: float) -> AgentDecision:
        lane = estimate_lane_steering(rgb)
        if lane.found:
            steer = 0.72 * lane.steer_rad + 0.28 * self.prev_steer
            self.prev_steer = steer
        else:
            steer = 0.85 * self.prev_steer

        dets = list(self.detector(rgb))
        self.stop_sign_cooldown = max(0.0, self.stop_sign_cooldown - dt)

        # Evaluate active hazard near/in ego lane
        hazards = [
            d
            for d in dets
            if d.class_name == "hazard"
            and d.conf >= 0.35
            and 0.22 <= d.xc <= 0.78
            and (d.yc + 0.5 * d.h) >= 0.54
            and d.h >= 0.055
        ]
        if hazards or self.hazard_stopped:
            if hazards:
                self.hazard_stopped = True
                return AgentDecision(0.0, 0.0, "HAZARD_STOP", lane, dets)
            self.hazard_stopped = False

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
                return AgentDecision(0.0, 0.0, "RED_LIGHT_WAIT", lane, dets)

        if self.holding_red:
            return AgentDecision(0.0, 0.0, "RED_LIGHT_WAIT", lane, dets)

        # Evaluate stop sign dwell state machine (wait closer to stop line so front bumper enters stop zone)
        stop_signs = [
            d for d in dets if d.class_name == "sign_stop" and d.conf >= 0.45 and d.xc >= 0.35
        ]
        if self.in_stop_dwell:
            self.stop_sign_dwell += dt
            if self.stop_sign_dwell >= 0.65:
                self.in_stop_dwell = False
                self.stop_sign_cooldown = 5.0
                return AgentDecision(self.cruise_speed, steer, "STOP_SIGN_GO", lane, dets)
            return AgentDecision(0.0, 0.0, "STOP_SIGN_DWELL", lane, dets)

        if stop_signs and self.stop_sign_cooldown <= 0.0:
            biggest_stop = max(stop_signs, key=lambda d: d.h)
            if biggest_stop.h >= 0.125:
                self.in_stop_dwell = True
                self.stop_sign_dwell = 0.0
                return AgentDecision(0.0, 0.0, "STOP_SIGN_DWELL", lane, dets)
            if biggest_stop.h >= 0.080:
                return AgentDecision(self.slow_speed, steer, "STOP_SIGN_APPROACH", lane, dets)

        # Slow slightly in tight curves
        speed = self.slow_speed if abs(steer) > 0.28 else self.cruise_speed
        return AgentDecision(speed, steer, "CRUISE", lane, dets)
