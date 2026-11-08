"""Road reference-line geometry: straight lines and constant-curvature arcs.

Track frame (shared with the UE side): right-handed, metres, x east, y north, heading in
radians counter-clockwise from +x. Lateral offset ``d`` is positive to the left of the
direction of travel. ``s`` is the station (arc length) along the road reference line.

The UE implementation (``Source/MiniCarTwin/.../TrackDefinition.cpp``) mirrors this file;
the bake metadata stores reference samples so both can be checked against each other.
"""

from __future__ import annotations

import math
from dataclasses import dataclass

import numpy as np

TWO_PI = 2.0 * math.pi


def wrap_angle(angle: float) -> float:
    """Wrap an angle to [-pi, pi)."""
    return (angle + math.pi) % TWO_PI - math.pi


@dataclass(frozen=True)
class Pose2D:
    x: float
    y: float
    heading: float  # rad

    def offset(self, lateral: float) -> Pose2D:
        """Same heading, moved ``lateral`` metres to the left."""
        return Pose2D(
            self.x - lateral * math.sin(self.heading),
            self.y + lateral * math.cos(self.heading),
            self.heading,
        )


@dataclass(frozen=True)
class Segment:
    """A line (``curvature == 0``) or an arc (``+1/R`` turns left, ``-1/R`` turns right)."""

    station: float  # s at the segment start
    length: float  # arc length, m
    curvature: float  # 1/m
    start: Pose2D

    @property
    def end_station(self) -> float:
        return self.station + self.length

    def pose_at(self, u: float) -> Pose2D:
        """Pose ``u`` metres after the segment start."""
        x0, y0, h0 = self.start.x, self.start.y, self.start.heading
        k = self.curvature
        if k == 0.0:
            return Pose2D(x0 + u * math.cos(h0), y0 + u * math.sin(h0), h0)
        h = h0 + k * u
        return Pose2D(x0 + (math.sin(h) - math.sin(h0)) / k, y0 - (math.cos(h) - math.cos(h0)) / k, h)

    def end(self) -> Pose2D:
        return self.pose_at(self.length)

    def bounds(self, margin: float) -> tuple[float, float, float, float]:
        """Conservative (xmin, xmax, ymin, ymax) of the band within ``margin`` of the segment."""
        count = 2 if self.curvature == 0.0 else 65
        points = [self.pose_at(self.length * i / (count - 1)) for i in range(count)]
        xs = [p.x for p in points]
        ys = [p.y for p in points]
        # sagitta between arc samples is below 1e-3 * R for 64 pieces of <= 360 deg; 1 cm covers it
        pad = margin + (0.0 if self.curvature == 0.0 else 0.01)
        return min(xs) - pad, max(xs) + pad, min(ys) - pad, max(ys) + pad

    def project(self, px: np.ndarray, py: np.ndarray) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
        """Closest point on the segment for each query point.

        Returns ``(u, d, dist2)``: distance from the segment start (clamped to the segment),
        signed lateral offset (left positive) and squared distance to the closest point.
        """
        x0, y0, h0 = self.start.x, self.start.y, self.start.heading
        k = self.curvature
        if k == 0.0:
            c, s = math.cos(h0), math.sin(h0)
            dx = px - x0
            dy = py - y0
            along = dx * c + dy * s
            d = dy * c - dx * s
            u = np.clip(along, 0.0, self.length)
            excess = along - u
            return u, d, excess * excess + d * d

        radius = 1.0 / abs(k)
        sign = 1.0 if k > 0.0 else -1.0
        cx = x0 - math.sin(h0) / k
        cy = y0 + math.cos(h0) / k
        vx = px - cx
        vy = py - cy
        r = np.hypot(vx, vy)
        a0 = math.atan2(y0 - cy, x0 - cx)
        sweep = self.length / radius
        # angle travelled from the start radius in the direction of travel, centred on the arc middle
        delta = np.mod(sign * (np.arctan2(vy, vx) - a0) - 0.5 * sweep + math.pi, TWO_PI) - math.pi + 0.5 * sweep
        delta_c = np.clip(delta, 0.0, sweep)
        u = delta_c * radius
        d = sign * (radius - r)
        angle = a0 + sign * delta_c
        qx = cx + radius * np.cos(angle)
        qy = cy + radius * np.sin(angle)
        return u, d, (px - qx) ** 2 + (py - qy) ** 2


@dataclass(frozen=True)
class Projection:
    """Per-point projection onto a road (arrays of equal shape)."""

    s: np.ndarray
    d: np.ndarray
    heading: np.ndarray
    curvature: np.ndarray
    dist2: np.ndarray


@dataclass(frozen=True)
class Road:
    """Reference line made of G1-continuous segments. Two lanes, one per direction."""

    id: str
    closed: bool
    segments: tuple[Segment, ...]
    lane_width: float
    shoulder: float

    @property
    def length(self) -> float:
        return self.segments[-1].end_station

    @property
    def half_width(self) -> float:
        """Half width of the paved surface (lane + shoulder on each side)."""
        return self.lane_width + self.shoulder

    def wrap(self, s: float) -> float:
        if self.closed:
            return s % self.length
        return min(max(s, 0.0), self.length)

    def segment_at(self, s: float) -> Segment:
        s = self.wrap(s)
        for segment in self.segments:
            if s <= segment.end_station:
                return segment
        return self.segments[-1]

    def pose_at(self, s: float) -> Pose2D:
        s = self.wrap(s)
        segment = self.segment_at(s)
        return segment.pose_at(s - segment.station)

    def project(self, px: np.ndarray, py: np.ndarray) -> Projection:
        px = np.asarray(px, dtype=np.float64)
        py = np.asarray(py, dtype=np.float64)
        best = np.full(px.shape, np.inf)
        s_out = np.zeros(px.shape)
        d_out = np.zeros(px.shape)
        h_out = np.zeros(px.shape)
        k_out = np.zeros(px.shape)
        for segment in self.segments:
            u, d, dist2 = segment.project(px, py)
            better = dist2 < best
            best = np.where(better, dist2, best)
            s_out = np.where(better, segment.station + u, s_out)
            d_out = np.where(better, d, d_out)
            h_out = np.where(better, segment.start.heading + segment.curvature * u, h_out)
            k_out = np.where(better, segment.curvature, k_out)
        if self.closed:
            s_out = np.mod(s_out, self.length)
        return Projection(s_out, d_out, h_out, k_out, best)

    def samples(self, step: float) -> list[tuple[float, Pose2D]]:
        count = max(1, int(math.floor(self.length / step + 1e-9)))
        stations = [i * step for i in range(count)]
        if not self.closed:
            stations.append(self.length)
        return [(s, self.pose_at(s)) for s in stations]


def build_road(
    road_id: str,
    closed: bool,
    start: Pose2D,
    pieces: list[tuple[float, float]],
    lane_width: float,
    shoulder: float,
    closure_tolerance: float = 1e-6,
) -> Road:
    """Chain ``(length, curvature)`` pieces from ``start``. Raises ``ValueError`` if a closed road does not close."""
    segments = []
    pose = start
    station = 0.0
    for length, curvature in pieces:
        segment = Segment(station, length, curvature, pose)
        segments.append(segment)
        pose = segment.end()
        station = segment.end_station
    road = Road(road_id, closed, tuple(segments), lane_width, shoulder)
    if closed:
        end = road.segments[-1].end()
        gap = math.hypot(end.x - start.x, end.y - start.y)
        heading_gap = abs(wrap_angle(end.heading - start.heading))
        if gap > closure_tolerance or heading_gap > closure_tolerance:
            raise ValueError(
                f"road '{road_id}' is marked closed but ends {gap:.6f} m / {math.degrees(heading_gap):.4f} deg from its start"
            )
    return road
