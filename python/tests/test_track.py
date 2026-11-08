"""Track layout parsing, road geometry and mat baking."""

import copy
import json
import math

import numpy as np
import pytest

from minicar_twin.paths import LAYOUTS_DIR, STYLES_DIR
from minicar_twin.track import MatLabel, Paint, TrackFormatError, load_layout, load_style
from minicar_twin.track.bake import bake, write_bake
from minicar_twin.track.schema import parse_layout

RING = LAYOUTS_DIR / "ring.json"
DEFAULT_STYLE = STYLES_DIR / "default.json"
LOW_RES = 128  # px/m, fast enough for unit tests


@pytest.fixture(scope="module")
def layout():
    return load_layout(RING)


@pytest.fixture(scope="module")
def style():
    return load_style(DEFAULT_STYLE)


@pytest.fixture(scope="module")
def baked(layout, style):
    return bake(layout, style, px_per_m=LOW_RES)


def ring_data():
    return json.loads(RING.read_text(encoding="utf-8"))


def label_at(layout, result, x, y):
    col = int((x + layout.mat_size[0] / 2) * result.px_per_m)
    row = int((layout.mat_size[1] / 2 - y) * result.px_per_m)
    return MatLabel(result.label[row, col])


def test_ring_closes_with_expected_length(layout):
    road = layout.road("main").road
    assert road.closed
    assert road.length == pytest.approx(2 * (4.0 + 2.0) + 2 * math.pi * 1.0, abs=1e-9)
    end = road.segments[-1].end()
    assert (end.x, end.y) == pytest.approx((-2.0, -2.0), abs=1e-9)


def test_segments_join_without_gaps(layout):
    road = layout.road("main").road
    for previous, current in zip(road.segments, road.segments[1:]):
        end = previous.end()
        assert (end.x, end.y, end.heading) == pytest.approx((current.start.x, current.start.y, current.start.heading), abs=1e-9)
        assert previous.end_station == pytest.approx(current.station)


def test_projection_recovers_station_and_offset(layout):
    road = layout.road("main").road
    rng = np.random.default_rng(0)
    s = rng.uniform(0.0, road.length, 500)
    d = rng.uniform(-road.half_width, road.half_width, 500)
    points = [road.pose_at(si).offset(di) for si, di in zip(s, d)]
    proj = road.project(np.array([p.x for p in points]), np.array([p.y for p in points]))
    ds = np.mod(proj.s - s + road.length / 2, road.length) - road.length / 2
    assert np.max(np.abs(ds)) < 1e-9
    assert np.max(np.abs(proj.d - d)) < 1e-9


def test_placements_follow_the_road(layout):
    spawn = layout.resolve(layout.spawn)
    assert (spawn.x, spawn.y, spawn.heading) == pytest.approx((-1.6, -2.2, 0.0), abs=1e-9)
    signal = layout.resolve(next(p for p in layout.props if p.id == "signal_south").placement)
    # 0.58 m right of the road at s = 2.2, facing oncoming traffic
    assert (signal.x, signal.y) == pytest.approx((0.2, -2.58), abs=1e-9)
    assert math.cos(signal.heading) == pytest.approx(-1.0)


@pytest.mark.parametrize(
    ("x", "y", "expected"),
    [
        (-1.0, -2.2, MatLabel.ROAD),  # right lane centre
        (-1.0, -2.4, MatLabel.LANE_SOLID),  # right edge line
        (-1.0, -1.6, MatLabel.LANE_SOLID),  # left edge line
        (-1.925, -2.0, MatLabel.LANE_DASHED),  # centre line, middle of a dash (s = 0.075)
        (-1.775, -2.0, MatLabel.ROAD),  # centre line, middle of a gap (s = 0.225)
        (-0.5, -2.0, MatLabel.LANE_SOLID),  # centre line inside a solid range (s = 1.5)
        (0.2, -2.2, MatLabel.STOP_LINE),  # stop line, right lane (s = 2.2)
        (0.2, -1.8, MatLabel.ROAD),  # same station, left lane has no stop line
        (0.9, -1.8, MatLabel.STOP_LINE),  # opposite-direction stop line (s = 2.9, left lane)
        (0.55, -2.0, MatLabel.CROSSWALK),  # middle stripe sits where the centre line would be
        (2.0 + 1.2 * math.cos(-math.pi / 4), -1.0 + 1.2 * math.sin(-math.pi / 4), MatLabel.ROAD),  # curve, right lane
        (2.0 + 1.4 * math.cos(-math.pi / 4), -1.0 + 1.4 * math.sin(-math.pi / 4), MatLabel.LANE_SOLID),  # curve, outer edge
        (2.0 + 0.6 * math.cos(-math.pi / 4), -1.0 + 0.6 * math.sin(-math.pi / 4), MatLabel.LANE_SOLID),  # curve, inner edge
        (0.0, 0.0, MatLabel.OFF_ROAD),  # infield
        (-3.9, 2.9, MatLabel.OFF_ROAD),  # mat corner
    ],
)
def test_label_texture_at_known_points(layout, baked, x, y, expected):
    assert label_at(layout, baked, x, y) == expected


def test_label_texture_uses_only_defined_ids(baked):
    assert set(np.unique(baked.label)) <= {int(v) for v in MatLabel}


def test_colour_texture_matches_labels(baked):
    luma = baked.rgb.astype(np.float64) @ np.array([0.2126, 0.7152, 0.0722])
    edge = luma[(baked.label == MatLabel.LANE_SOLID) & (baked.paint == Paint.EDGE)]
    road = luma[baked.label == MatLabel.ROAD]
    assert edge.mean() > 180
    assert road.mean() < 90


def test_bake_is_deterministic(layout, style, baked):
    again = bake(layout, style, px_per_m=LOW_RES)
    assert np.array_equal(again.rgb, baked.rgb)
    assert np.array_equal(again.label, baked.label)


def test_written_bake_metadata(layout, style, baked, tmp_path):
    meta = write_bake(layout, style, baked, tmp_path)
    assert {"mat_rgb.png", "mat_label.png", "mat_label_preview.png", "bake.json"} <= {p.name for p in tmp_path.iterdir()}
    assert meta["layout"]["sha1"] == layout.sha1 and len(layout.sha1) == 40
    assert meta["mat"]["size_px"] == [8 * LOW_RES, 6 * LOW_RES]
    assert meta["label_ids"] == {label.name.lower(): int(label) for label in MatLabel}
    samples = meta["roads"][0]["samples"]
    assert samples[0] == {"s": 0.0, "x": -2.0, "y": -2.0, "heading_deg": 0.0}
    assert all(-180.0 <= s["heading_deg"] < 180.0 for s in samples)


def test_unknown_road_reference_is_rejected():
    data = ring_data()
    data["stop_lines"][0]["road"] = "nowhere"
    with pytest.raises(TrackFormatError, match="unknown road 'nowhere'"):
        parse_layout(data)


def test_closed_road_must_close():
    data = ring_data()
    data["roads"][0]["segments"][0]["length"] = 3.9
    with pytest.raises(TrackFormatError, match="marked closed"):
        parse_layout(data)


def test_props_must_stay_on_the_mat():
    data = copy.deepcopy(ring_data())
    data["props"][0]["lateral"] = -2.0
    with pytest.raises(TrackFormatError, match="outside the mat"):
        parse_layout(data)


def test_format_header_is_checked():
    data = ring_data()
    data["format_version"] = 99
    with pytest.raises(TrackFormatError, match="unsupported version"):
        parse_layout(data)
