"""Track layout (``tracks/layouts/*.json``) and style (``tracks/styles/*.json``) files.

A layout is geometry only: roads, markings, stop lines, crosswalks, props and the spawn pose.
A style is how the mat is printed (colours, grain). The same layout baked with different
styles gives the texture sets used for domain randomisation and holdout evaluation.
"""

from __future__ import annotations

import hashlib
import json
import math
from dataclasses import dataclass
from pathlib import Path
from typing import Any

from .geometry import Pose2D, Road, build_road
from .labels import Paint

LAYOUT_FORMAT = "minicar-track"
STYLE_FORMAT = "minicar-track-style"
FORMAT_VERSION = 1

MARKING_KINDS = ("edge", "center")
STOP_LINE_LANES = ("right", "left", "both")
PROP_TYPES = ("traffic_light", "sign_stop", "sign_left", "hazard", "car")

_MISSING = object()


class TrackFormatError(ValueError):
    """A layout or style file is malformed or inconsistent."""


@dataclass(frozen=True)
class Marking:
    id: str
    kind: str
    offset: float
    width: float
    dash: float | None = None
    gap: float | None = None
    phase: float = 0.0
    solid: tuple[tuple[float, float], ...] = ()
    gaps: tuple[tuple[float, float], ...] = ()

    @property
    def dashed(self) -> bool:
        return self.dash is not None


@dataclass(frozen=True)
class RoadSpec:
    road: Road
    markings: tuple[Marking, ...]


@dataclass(frozen=True)
class StopLine:
    id: str
    road: str
    s: float
    width: float
    lanes: str


@dataclass(frozen=True)
class Crosswalk:
    id: str
    road: str
    s: float
    length: float
    stripe_width: float
    stripe_gap: float


@dataclass(frozen=True)
class Placement:
    road: str
    s: float
    lateral: float
    yaw_deg: float


@dataclass(frozen=True)
class Prop:
    id: str
    type: str
    placement: Placement
    stop_line: str | None


@dataclass(frozen=True)
class Layout:
    id: str
    description: str
    mat_size: tuple[float, float]
    px_per_m: int
    wall_height: float
    wall_thickness: float
    roads: tuple[RoadSpec, ...]
    stop_lines: tuple[StopLine, ...]
    crosswalks: tuple[Crosswalk, ...]
    props: tuple[Prop, ...]
    spawn: Placement
    source_path: Path | None
    sha1: str

    def road(self, road_id: str) -> RoadSpec:
        for spec in self.roads:
            if spec.road.id == road_id:
                return spec
        raise KeyError(road_id)

    def resolve(self, placement: Placement) -> Pose2D:
        """World pose of a placement: road pose at ``s``, moved ``lateral`` left, rotated by ``yaw_deg``."""
        base = self.road(placement.road).road.pose_at(placement.s).offset(placement.lateral)
        return Pose2D(base.x, base.y, base.heading + math.radians(placement.yaw_deg))

    def size_px(self, px_per_m: int | None = None) -> tuple[int, int]:
        ppm = px_per_m or self.px_per_m
        return round(self.mat_size[0] * ppm), round(self.mat_size[1] * ppm)


@dataclass(frozen=True)
class PaintStyle:
    color: tuple[int, int, int]
    grain: float
    mottle: float


@dataclass(frozen=True)
class Style:
    id: str
    description: str
    seed: int
    mottle_scale_m: float
    paints: dict[Paint, PaintStyle]
    source_path: Path | None
    sha1: str


class _Reader:
    """Typed access to JSON values with file/field context in error messages."""

    def __init__(self, source: str):
        self.source = source

    def fail(self, where: str, message: str):
        raise TrackFormatError(f"{self.source}: {where}: {message}")

    def obj(self, value: Any, where: str) -> dict:
        if not isinstance(value, dict):
            self.fail(where, "expected an object")
        return value

    def get(self, obj: dict, key: str, where: str, default: Any = _MISSING) -> Any:
        if key not in obj:
            if default is _MISSING:
                self.fail(where, f"missing '{key}'")
            return default
        return obj[key]

    def num(self, obj: dict, key: str, where: str, default: Any = _MISSING, positive: bool = False) -> float:
        value = self.get(obj, key, where, default)
        if value is None:
            return value
        if isinstance(value, bool) or not isinstance(value, (int, float)) or not math.isfinite(value):
            self.fail(f"{where}.{key}", "expected a finite number")
        if positive and value <= 0:
            self.fail(f"{where}.{key}", "must be > 0")
        return float(value)

    def text(self, obj: dict, key: str, where: str, default: Any = _MISSING, choices: tuple[str, ...] = ()) -> str:
        value = self.get(obj, key, where, default)
        if value is None:
            return value
        if not isinstance(value, str) or not value:
            self.fail(f"{where}.{key}", "expected a non-empty string")
        if choices and value not in choices:
            self.fail(f"{where}.{key}", f"'{value}' is not one of {list(choices)}")
        return value

    def items(self, obj: dict, key: str, where: str, default: Any = _MISSING) -> list:
        value = self.get(obj, key, where, default)
        if not isinstance(value, list):
            self.fail(f"{where}.{key}", "expected a list")
        return value

    def ranges(self, obj: dict, key: str, where: str) -> tuple[tuple[float, float], ...]:
        out = []
        for i, pair in enumerate(self.items(obj, key, where, [])):
            if (
                not isinstance(pair, list)
                or len(pair) != 2
                or not all(isinstance(v, (int, float)) and not isinstance(v, bool) for v in pair)
            ):
                self.fail(f"{where}.{key}[{i}]", "expected [start, end]")
            out.append((float(pair[0]), float(pair[1])))
        return tuple(out)

    def header(self, data: dict, expected_format: str):
        fmt = self.text(data, "format", "$")
        if fmt != expected_format:
            self.fail("$.format", f"expected '{expected_format}', got '{fmt}'")
        version = self.get(data, "format_version", "$")
        if version != FORMAT_VERSION:
            self.fail("$.format_version", f"unsupported version {version} (expected {FORMAT_VERSION})")


def _unique(reader: _Reader, ids: list[str], where: str):
    seen = set()
    for value in ids:
        if value in seen:
            reader.fail(where, f"duplicate id '{value}'")
        seen.add(value)


def _read_json(path: Path) -> tuple[dict, str]:
    raw = Path(path).read_bytes()
    try:
        data = json.loads(raw.decode("utf-8"))
    except (UnicodeDecodeError, json.JSONDecodeError) as exc:
        raise TrackFormatError(f"{path}: invalid JSON: {exc}") from exc
    return data, hashlib.sha1(raw).hexdigest()


def load_layout(path: Path) -> Layout:
    data, sha1 = _read_json(path)
    return parse_layout(data, source=str(path), source_path=Path(path), sha1=sha1)


def load_style(path: Path) -> Style:
    data, sha1 = _read_json(path)
    return parse_style(data, source=str(path), source_path=Path(path), sha1=sha1)


def parse_layout(data: Any, source: str = "<layout>", source_path: Path | None = None, sha1: str = "") -> Layout:
    r = _Reader(source)
    data = r.obj(data, "$")
    r.header(data, LAYOUT_FORMAT)
    layout_id = r.text(data, "id", "$")

    mat = r.obj(r.get(data, "mat", "$"), "$.mat")
    size = r.items(mat, "size", "$.mat")
    if len(size) != 2:
        r.fail("$.mat.size", "expected [width, height]")
    mat_size = (r.num({"w": size[0]}, "w", "$.mat.size[0]", positive=True), r.num({"h": size[1]}, "h", "$.mat.size[1]", positive=True))
    px_per_m = r.num(mat, "px_per_m", "$.mat", positive=True)
    if px_per_m != int(px_per_m):
        r.fail("$.mat.px_per_m", "must be an integer")
    px_per_m = int(px_per_m)
    for axis, extent in zip("xy", mat_size):
        pixels = extent * px_per_m
        if abs(pixels - round(pixels)) > 1e-6:
            r.fail("$.mat", f"size along {axis} ({extent} m) times px_per_m is not a whole number of pixels")

    arena = r.obj(r.get(data, "arena", "$", {}), "$.arena")
    wall_height = r.num(arena, "wall_height", "$.arena", 0.25, positive=True)
    wall_thickness = r.num(arena, "wall_thickness", "$.arena", 0.04, positive=True)

    roads = []
    road_items = r.items(data, "roads", "$")
    if not road_items:
        r.fail("$.roads", "at least one road is required")
    for i, item in enumerate(road_items):
        where = f"$.roads[{i}]"
        item = r.obj(item, where)
        road_id = r.text(item, "id", where)
        start = r.obj(r.get(item, "start", where), f"{where}.start")
        start_pose = Pose2D(
            r.num(start, "x", f"{where}.start"),
            r.num(start, "y", f"{where}.start"),
            math.radians(r.num(start, "heading_deg", f"{where}.start")),
        )
        pieces = []
        segment_items = r.items(item, "segments", where)
        if not segment_items:
            r.fail(f"{where}.segments", "at least one segment is required")
        for j, seg in enumerate(segment_items):
            seg_where = f"{where}.segments[{j}]"
            seg = r.obj(seg, seg_where)
            kind = r.text(seg, "type", seg_where, choices=("line", "arc"))
            if kind == "line":
                pieces.append((r.num(seg, "length", seg_where, positive=True), 0.0))
            else:
                radius = r.num(seg, "radius", seg_where, positive=True)
                angle = math.radians(r.num(seg, "angle_deg", seg_where))
                if angle == 0.0:
                    r.fail(f"{seg_where}.angle_deg", "must not be 0")
                pieces.append((radius * abs(angle), math.copysign(1.0 / radius, angle)))
        closed = r.get(item, "closed", where, False)
        if not isinstance(closed, bool):
            r.fail(f"{where}.closed", "expected true or false")
        lane_width = r.num(item, "lane_width", where, positive=True)
        shoulder = r.num(item, "shoulder", where, 0.0)
        if shoulder < 0:
            r.fail(f"{where}.shoulder", "must be >= 0")
        try:
            road = build_road(road_id, closed, start_pose, pieces, lane_width, shoulder)
        except ValueError as exc:
            r.fail(where, str(exc))

        markings = []
        for j, mk in enumerate(r.items(item, "markings", where, [])):
            mk_where = f"{where}.markings[{j}]"
            mk = r.obj(mk, mk_where)
            dash = r.num(mk, "dash", mk_where, None)
            gap = r.num(mk, "gap", mk_where, None)
            if (dash is None) != (gap is None):
                r.fail(mk_where, "'dash' and 'gap' must be given together")
            if dash is not None and (dash <= 0 or gap <= 0):
                r.fail(mk_where, "'dash' and 'gap' must be > 0")
            marking = Marking(
                id=r.text(mk, "id", mk_where),
                kind=r.text(mk, "kind", mk_where, choices=MARKING_KINDS),
                offset=r.num(mk, "offset", mk_where),
                width=r.num(mk, "width", mk_where, positive=True),
                dash=dash,
                gap=gap,
                phase=r.num(mk, "phase", mk_where, 0.0),
                solid=r.ranges(mk, "solid", mk_where),
                gaps=r.ranges(mk, "gaps", mk_where),
            )
            for name, spans in (("solid", marking.solid), ("gaps", marking.gaps)):
                for a, b in spans:
                    _check_station(r, road, a, f"{mk_where}.{name}")
                    _check_station(r, road, b, f"{mk_where}.{name}")
            if abs(marking.offset) > road.half_width:
                r.fail(f"{mk_where}.offset", f"outside the paved surface (half width {road.half_width} m)")
            markings.append(marking)
        _unique(r, [m.id for m in markings], f"{where}.markings")
        roads.append(RoadSpec(road, tuple(markings)))
    _unique(r, [spec.road.id for spec in roads], "$.roads")
    roads_by_id = {spec.road.id: spec.road for spec in roads}

    def road_ref(obj: dict, where: str) -> Road:
        road_id = r.text(obj, "road", where)
        if road_id not in roads_by_id:
            r.fail(f"{where}.road", f"unknown road '{road_id}'")
        return roads_by_id[road_id]

    stop_lines = []
    for i, item in enumerate(r.items(data, "stop_lines", "$", [])):
        where = f"$.stop_lines[{i}]"
        item = r.obj(item, where)
        road = road_ref(item, where)
        stop_line = StopLine(
            id=r.text(item, "id", where),
            road=road.id,
            s=r.num(item, "s", where),
            width=r.num(item, "width", where, positive=True),
            lanes=r.text(item, "lanes", where, "right", choices=STOP_LINE_LANES),
        )
        _check_station(r, road, stop_line.s, f"{where}.s")
        stop_lines.append(stop_line)
    _unique(r, [x.id for x in stop_lines], "$.stop_lines")
    stop_line_ids = {x.id for x in stop_lines}

    crosswalks = []
    for i, item in enumerate(r.items(data, "crosswalks", "$", [])):
        where = f"$.crosswalks[{i}]"
        item = r.obj(item, where)
        road = road_ref(item, where)
        crosswalk = Crosswalk(
            id=r.text(item, "id", where),
            road=road.id,
            s=r.num(item, "s", where),
            length=r.num(item, "length", where, positive=True),
            stripe_width=r.num(item, "stripe_width", where, positive=True),
            stripe_gap=r.num(item, "stripe_gap", where, positive=True),
        )
        _check_station(r, road, crosswalk.s, f"{where}.s")
        crosswalks.append(crosswalk)
    _unique(r, [x.id for x in crosswalks], "$.crosswalks")

    def placement(obj: dict, where: str) -> Placement:
        road = road_ref(obj, where)
        result = Placement(
            road=road.id,
            s=r.num(obj, "s", where),
            lateral=r.num(obj, "lateral", where, 0.0),
            yaw_deg=r.num(obj, "yaw_deg", where, 0.0),
        )
        _check_station(r, road, result.s, f"{where}.s")
        return result

    props = []
    for i, item in enumerate(r.items(data, "props", "$", [])):
        where = f"$.props[{i}]"
        item = r.obj(item, where)
        stop_line = r.text(item, "stop_line", where, None)
        if stop_line is not None and stop_line not in stop_line_ids:
            r.fail(f"{where}.stop_line", f"unknown stop line '{stop_line}'")
        props.append(
            Prop(
                id=r.text(item, "id", where),
                type=r.text(item, "type", where, choices=PROP_TYPES),
                placement=placement(item, where),
                stop_line=stop_line,
            )
        )
    _unique(r, [x.id for x in props], "$.props")

    spawn = placement(r.obj(r.get(data, "spawn", "$"), "$.spawn"), "$.spawn")

    layout = Layout(
        id=layout_id,
        description=r.text(data, "description", "$", ""),
        mat_size=mat_size,
        px_per_m=px_per_m,
        wall_height=wall_height,
        wall_thickness=wall_thickness,
        roads=tuple(roads),
        stop_lines=tuple(stop_lines),
        crosswalks=tuple(crosswalks),
        props=tuple(props),
        spawn=spawn,
        source_path=source_path,
        sha1=sha1,
    )
    _check_inside_mat(r, layout)
    return layout


def _check_station(r: _Reader, road: Road, s: float, where: str):
    if not (0.0 <= s <= road.length):
        r.fail(where, f"station {s} outside road '{road.id}' (0..{road.length:.4f} m)")


def _check_inside_mat(r: _Reader, layout: Layout, step: float = 0.05):
    half_w, half_h = layout.mat_size[0] / 2.0, layout.mat_size[1] / 2.0
    for spec in layout.roads:
        road = spec.road
        for s, pose in road.samples(step):
            for side in (-road.half_width, road.half_width):
                p = pose.offset(side)
                if abs(p.x) > half_w + 1e-9 or abs(p.y) > half_h + 1e-9:
                    r.fail(f"road '{road.id}'", f"paved surface leaves the mat near s={s:.2f} m ({p.x:.3f}, {p.y:.3f})")
    for prop in layout.props:
        p = layout.resolve(prop.placement)
        if abs(p.x) > half_w or abs(p.y) > half_h:
            r.fail(f"prop '{prop.id}'", f"placed outside the mat at ({p.x:.3f}, {p.y:.3f})")


def parse_style(data: Any, source: str = "<style>", source_path: Path | None = None, sha1: str = "") -> Style:
    r = _Reader(source)
    data = r.obj(data, "$")
    r.header(data, STYLE_FORMAT)
    paints_obj = r.obj(r.get(data, "paints", "$"), "$.paints")
    paints = {}
    for paint in Paint:
        key = paint.name.lower()
        where = f"$.paints.{key}"
        entry = r.obj(r.get(paints_obj, key, "$.paints"), where)
        color = r.items(entry, "color", where)
        if len(color) != 3 or not all(isinstance(c, int) and not isinstance(c, bool) and 0 <= c <= 255 for c in color):
            r.fail(f"{where}.color", "expected [r, g, b] with integers 0..255")
        grain = r.num(entry, "grain", where, 0.0)
        mottle = r.num(entry, "mottle", where, 0.0)
        if grain < 0 or mottle < 0:
            r.fail(where, "'grain' and 'mottle' must be >= 0")
        paints[paint] = PaintStyle(tuple(color), grain, mottle)
    unknown = set(paints_obj) - {p.name.lower() for p in Paint}
    if unknown:
        r.fail("$.paints", f"unknown paints {sorted(unknown)}")
    seed = r.get(data, "seed", "$", 0)
    if not isinstance(seed, int) or isinstance(seed, bool) or seed < 0:
        r.fail("$.seed", "expected a non-negative integer")
    return Style(
        id=r.text(data, "id", "$"),
        description=r.text(data, "description", "$", ""),
        seed=seed,
        mottle_scale_m=r.num(data, "mottle_scale_m", "$", 0.25, positive=True),
        paints=paints,
        source_path=source_path,
        sha1=sha1,
    )
