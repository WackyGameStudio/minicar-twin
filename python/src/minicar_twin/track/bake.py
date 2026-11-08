"""Bake a layout + style into mat textures and bake metadata.

Outputs in ``data/tracks/<layout>/<style>/`` (generated, not committed):

- ``mat_rgb.png``: sRGB colour texture shown on the mat in UE
- ``mat_label.png``: 8-bit ``MatLabel`` ids, ground truth for lane segmentation
- ``mat_label_preview.png``: colour-coded labels for people
- ``bake.json``: sizes, label ids, source hashes and reference samples for the UE cross-check

Both textures come from one classifier evaluated in road coordinates ``(s, d)``, so the colour
image and the labels cannot drift apart. The colour image is 2x2 supersampled (in linear light);
the label image is sampled once at each pixel centre (no blending of ids).
"""

from __future__ import annotations

import hashlib
import json
import math
from dataclasses import dataclass
from pathlib import Path

import numpy as np
from PIL import Image

from ..paths import BAKED_TRACKS_DIR, repo_relative
from .geometry import wrap_angle
from .labels import LABEL_PREVIEW_COLORS, MatLabel, Paint
from .schema import Layout, RoadSpec, Style

BAKE_FORMAT = "minicar-track-bake"
BAKE_FORMAT_VERSION = 1
SAMPLE_STEP_M = 0.25

# 2x2 supersampling offsets in pixels (column, row)
SUBSAMPLE_OFFSETS = ((-0.25, -0.25), (0.25, -0.25), (-0.25, 0.25), (0.25, 0.25))
EDGE_MARGIN_PX = 2.0


@dataclass(frozen=True)
class BakeResult:
    rgb: np.ndarray  # (H, W, 3) uint8, sRGB
    label: np.ndarray  # (H, W) uint8 MatLabel
    paint: np.ndarray  # (H, W) uint8 Paint at pixel centres
    px_per_m: int


def srgb_to_linear(srgb: np.ndarray) -> np.ndarray:
    c = np.asarray(srgb, dtype=np.float64) / 255.0
    return np.where(c <= 0.04045, c / 12.92, ((c + 0.055) / 1.055) ** 2.4)


def linear_to_srgb(linear: np.ndarray) -> np.ndarray:
    lin = np.clip(np.asarray(linear, dtype=np.float64), 0.0, 1.0)
    return np.where(lin <= 0.0031308, 12.92 * lin, 1.055 * lin ** (1.0 / 2.4) - 0.055) * 255.0


def pixel_centers(layout: Layout, px_per_m: int) -> tuple[np.ndarray, np.ndarray]:
    """Track-frame x of each column and y of each row (row 0 is the north edge)."""
    width, height = layout.size_px(px_per_m)
    xs = -layout.mat_size[0] / 2.0 + (np.arange(width) + 0.5) / px_per_m
    ys = layout.mat_size[1] / 2.0 - (np.arange(height) + 0.5) / px_per_m
    return xs, ys


def _station_delta(s: np.ndarray, center: float, length: float, closed: bool) -> np.ndarray:
    if closed:
        return np.mod(s - center + 0.5 * length, length) - 0.5 * length
    return s - center


def _in_ranges(s: np.ndarray, ranges, length: float, closed: bool) -> np.ndarray:
    hit = np.zeros(s.shape, dtype=bool)
    for start, end in ranges:
        if closed and start > end:  # range wraps through s = 0
            hit |= (s >= start) | (s <= end)
        else:
            hit |= (s >= start) & (s <= end)
    return hit


def classify(spec: RoadSpec, layout: Layout, s: np.ndarray, d: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    """Paint and label for points given in road coordinates (later rules paint over earlier ones)."""
    road = spec.road
    if road.closed:
        s = np.mod(s, road.length)
    paint = np.full(s.shape, Paint.GROUND, dtype=np.uint8)
    label = np.full(s.shape, MatLabel.OFF_ROAD, dtype=np.uint8)

    on_road = np.abs(d) <= road.half_width
    paint[on_road] = Paint.ROAD
    label[on_road] = MatLabel.ROAD

    crosswalks = [c for c in layout.crosswalks if c.road == road.id]
    crosswalk_spans = [(c.s - 0.5 * c.length, c.s + 0.5 * c.length) for c in crosswalks]
    if road.closed:
        crosswalk_spans = [(a % road.length, b % road.length) for a, b in crosswalk_spans]

    for marking in spec.markings:
        lateral = np.abs(d - marking.offset) <= 0.5 * marking.width
        gaps = list(marking.gaps)
        if marking.kind == "center":
            gaps += crosswalk_spans  # the centre line stops at crosswalks
        visible = lateral & ~_in_ranges(s, gaps, road.length, road.closed)
        if marking.dashed:
            period = marking.dash + marking.gap
            dash_on = np.mod(s - marking.phase, period) < marking.dash
            solid = _in_ranges(s, marking.solid, road.length, road.closed)
            visible &= dash_on | solid
            marking_label = np.where(solid, MatLabel.LANE_SOLID, MatLabel.LANE_DASHED).astype(np.uint8)
        else:
            marking_label = np.full(s.shape, MatLabel.LANE_SOLID, dtype=np.uint8)
        paint[visible] = Paint.CENTER if marking.kind == "center" else Paint.EDGE
        label[visible] = marking_label[visible]

    for stop_line in layout.stop_lines:
        if stop_line.road != road.id:
            continue
        low, high = {"right": (-road.lane_width, 0.0), "left": (0.0, road.lane_width), "both": (-road.lane_width, road.lane_width)}[
            stop_line.lanes
        ]
        along = np.abs(_station_delta(s, stop_line.s, road.length, road.closed)) <= 0.5 * stop_line.width
        hit = along & (d >= low) & (d <= high)
        paint[hit] = Paint.STOP_LINE
        label[hit] = MatLabel.STOP_LINE

    for crosswalk in crosswalks:
        pitch = crosswalk.stripe_width + crosswalk.stripe_gap
        count = int(math.floor((2.0 * road.lane_width + crosswalk.stripe_gap) / pitch))
        first = -0.5 * (count * crosswalk.stripe_width + (count - 1) * crosswalk.stripe_gap)
        t = d - first
        index = np.floor(t / pitch)
        in_stripe = (t >= 0.0) & (index < count) & ((t - index * pitch) <= crosswalk.stripe_width)
        along = np.abs(_station_delta(s, crosswalk.s, road.length, road.closed)) <= 0.5 * crosswalk.length
        hit = along & in_stripe
        paint[hit] = Paint.CROSSWALK
        label[hit] = MatLabel.CROSSWALK

    return paint, label


def bake(layout: Layout, style: Style, px_per_m: int | None = None) -> BakeResult:
    ppm = int(px_per_m or layout.px_per_m)
    width, height = layout.size_px(ppm)
    xs, ys = pixel_centers(layout, ppm)
    half_w, half_h = layout.mat_size[0] / 2.0, layout.mat_size[1] / 2.0

    # nearest road reference point for every pixel near a road
    best = np.full((height, width), np.inf, dtype=np.float32)
    road_index = np.full((height, width), -1, dtype=np.int16)
    s_map = np.zeros((height, width), dtype=np.float32)
    d_map = np.zeros((height, width), dtype=np.float32)
    h_map = np.zeros((height, width), dtype=np.float32)
    k_map = np.zeros((height, width), dtype=np.float32)
    for ri, spec in enumerate(layout.roads):
        road = spec.road
        margin = road.half_width + EDGE_MARGIN_PX / ppm
        for segment in road.segments:
            x0, x1, y0, y1 = segment.bounds(margin)
            c0 = max(0, int(math.floor((x0 + half_w) * ppm)))
            c1 = min(width, int(math.ceil((x1 + half_w) * ppm)) + 1)
            r0 = max(0, int(math.floor((half_h - y1) * ppm)))
            r1 = min(height, int(math.ceil((half_h - y0) * ppm)) + 1)
            if c0 >= c1 or r0 >= r1:
                continue
            gx, gy = np.meshgrid(xs[c0:c1], ys[r0:r1])
            u, d, dist2 = segment.project(gx, gy)
            window = (slice(r0, r1), slice(c0, c1))
            better = dist2 < best[window]
            best[window][better] = dist2[better]
            road_index[window][better] = ri
            s_map[window][better] = segment.station + u[better]
            d_map[window][better] = d[better]
            h_map[window][better] = segment.start.heading + segment.curvature * u[better]
            k_map[window][better] = segment.curvature

    palette_linear = srgb_to_linear(np.array([style.paints[p].color for p in Paint], dtype=np.float64))
    paint = np.full((height, width), Paint.GROUND, dtype=np.uint8)
    label = np.full((height, width), MatLabel.OFF_ROAD, dtype=np.uint8)
    rgb = np.empty((height, width, 3), dtype=np.float32)
    rgb[:] = np.asarray(style.paints[Paint.GROUND].color, dtype=np.float32)

    for ri, spec in enumerate(layout.roads):
        road = spec.road
        margin = road.half_width + EDGE_MARGIN_PX / ppm
        rows, cols = np.nonzero((road_index == ri) & (best <= margin * margin))
        if rows.size == 0:
            continue
        s = s_map[rows, cols].astype(np.float64)
        d = d_map[rows, cols].astype(np.float64)
        heading = h_map[rows, cols].astype(np.float64)
        curvature = k_map[rows, cols].astype(np.float64)
        paint_c, label_c = classify(spec, layout, s, d)
        paint[rows, cols] = paint_c
        label[rows, cols] = label_c

        cos_h, sin_h = np.cos(heading), np.sin(heading)
        stretch = 1.0 / (1.0 - curvature * d)  # station change per metre along the offset curve
        accum = np.zeros((rows.size, 3), dtype=np.float64)
        for du, dv in SUBSAMPLE_OFFSETS:
            ox, oy = du / ppm, -dv / ppm  # rows grow southwards
            ds = (ox * cos_h + oy * sin_h) * stretch
            dd = oy * cos_h - ox * sin_h
            paint_sub, _ = classify(spec, layout, s + ds, d + dd)
            accum += palette_linear[paint_sub]
        rgb[rows, cols] = linear_to_srgb(accum / len(SUBSAMPLE_OFFSETS)).astype(np.float32)

    del best, road_index, s_map, d_map, h_map, k_map

    # print texture: per-pixel grain plus low-frequency mottle, amplitude chosen by the paint at the pixel centre
    rng = np.random.default_rng(style.seed)
    grain = rng.standard_normal((height, width), dtype=np.float32)
    cell_px = style.mottle_scale_m * ppm
    coarse = rng.standard_normal(
        (max(2, int(math.ceil(height / cell_px)) + 1), max(2, int(math.ceil(width / cell_px)) + 1)), dtype=np.float32
    )
    mottle = np.array(Image.fromarray(coarse).resize((width, height), Image.Resampling.BICUBIC), dtype=np.float32)
    spread = float(mottle.std())
    if spread > 0:
        mottle /= spread
    grain_amp = np.array([style.paints[p].grain for p in Paint], dtype=np.float32)[paint]
    mottle_amp = np.array([style.paints[p].mottle for p in Paint], dtype=np.float32)[paint]
    rgb += (grain * grain_amp + mottle * mottle_amp)[..., None]
    rgb_u8 = np.clip(np.rint(rgb), 0, 255).astype(np.uint8)

    return BakeResult(rgb=rgb_u8, label=label, paint=paint, px_per_m=ppm)


def _sha1(path: Path) -> str:
    return hashlib.sha1(path.read_bytes()).hexdigest()


def _pose_dict(pose) -> dict:
    heading = math.degrees(wrap_angle(pose.heading))
    return {"x": round(pose.x, 9), "y": round(pose.y, 9), "heading_deg": round(heading, 9)}


def bake_metadata(layout: Layout, style: Style, result: BakeResult, files: dict[str, str]) -> dict:
    height, width = result.label.shape
    counts = np.bincount(result.label.ravel(), minlength=len(MatLabel))
    roads = []
    for spec in layout.roads:
        road = spec.road
        samples = []
        for s, pose in road.samples(SAMPLE_STEP_M):
            samples.append({"s": round(s, 9), **_pose_dict(pose)})
        roads.append({"id": road.id, "closed": road.closed, "length": round(road.length, 9), "samples": samples})
    props = []
    for prop in layout.props:
        pose = layout.resolve(prop.placement)
        props.append({"id": prop.id, "type": prop.type, **_pose_dict(pose)})
    return {
        "format": BAKE_FORMAT,
        "format_version": BAKE_FORMAT_VERSION,
        "layout": {
            "id": layout.id,
            "path": repo_relative(layout.source_path) if layout.source_path else None,
            "sha1": layout.sha1,
        },
        "style": {
            "id": style.id,
            "path": repo_relative(style.source_path) if style.source_path else None,
            "sha1": style.sha1,
        },
        "mat": {
            "size_m": list(layout.mat_size),
            "px_per_m": result.px_per_m,
            "size_px": [width, height],
            "pixel_center": "x = -size_m[0]/2 + (col + 0.5)/px_per_m, y = size_m[1]/2 - (row + 0.5)/px_per_m",
        },
        "files": files,
        "label_ids": {label.name.lower(): int(label) for label in MatLabel},
        "label_pixels": {label.name.lower(): int(counts[label]) for label in MatLabel},
        "roads": roads,
        "spawn": _pose_dict(layout.resolve(layout.spawn)),
        "props": props,
    }


def label_preview(label: np.ndarray) -> np.ndarray:
    palette = np.zeros((256, 3), dtype=np.uint8)
    for value, color in LABEL_PREVIEW_COLORS.items():
        palette[int(value)] = color
    return palette[label]


def default_output_dir(layout: Layout, style: Style) -> Path:
    return BAKED_TRACKS_DIR / layout.id / style.id


def write_bake(layout: Layout, style: Style, result: BakeResult, out_dir: Path) -> dict:
    out_dir = Path(out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    names = {"rgb": "mat_rgb.png", "label": "mat_label.png", "label_preview": "mat_label_preview.png"}
    Image.fromarray(result.rgb).save(out_dir / names["rgb"], format="PNG", compress_level=6)
    Image.fromarray(result.label).save(out_dir / names["label"], format="PNG", compress_level=6)
    Image.fromarray(label_preview(result.label)).save(out_dir / names["label_preview"], format="PNG", compress_level=6)
    files = dict(names)
    files["sha1"] = {name: _sha1(out_dir / name) for name in (names["rgb"], names["label"])}
    meta = bake_metadata(layout, style, result, files)
    (out_dir / "bake.json").write_text(json.dumps(meta, indent=2) + "\n", encoding="utf-8")
    return meta
