"""Unit tests for Phase 1 V&V suite, ASAM XML export, latency buffer, and LiDAR AEB shield."""

from __future__ import annotations

import xml.etree.ElementTree as ET

import numpy as np

from minicar_twin.datagen.projector import YoloBox
from minicar_twin.drive.agent import Detection, MiniCarPerceptionAgent
from minicar_twin.paths import REPO_ROOT
from minicar_twin.track import load_layout
from minicar_twin.vv.asam_export import export_opendrive, export_openscenario
from minicar_twin.vv.run_vv import ControlLatencyBuffer
from minicar_twin.vv.scenarios import build_vv_scenarios


def test_vv_24_scenarios_matrix_and_ue_json():
    specs = build_vv_scenarios()
    assert len(specs) == 24
    ids = {s.scenario_id for s in specs}
    assert len(ids) == 24
    tracks = {s.track for s in specs}
    assert tracks == {"ring", "chicane"}
    categories = {s.category for s in specs}
    assert categories == {
        "static_rules",
        "lead_brake",
        "pedestrian_cross",
        "cut_in",
        "noisy_lidar",
        "fog_degradation",
    }
    for s in specs:
        payload = s.to_ue_scenario_json()
        assert "target_distance_m" in payload
        assert "npcs" in payload


def test_asam_opendrive_and_openscenario_export(tmp_path):
    specs = build_vv_scenarios()
    for track in ("ring", "chicane"):
        layout = load_layout(REPO_ROOT / "tracks" / "layouts" / f"{track}.json")
        xodr_path = export_opendrive(layout, tmp_path / f"{track}.xodr")
        root = ET.parse(xodr_path).getroot()
        assert root.tag == "OpenDRIVE"
        roads = root.findall("road")
        assert len(roads) == len(layout.roads)
        assert roads[0].find("planView") is not None
        assert roads[0].find("lanes") is not None

    lead_spec = next(s for s in specs if s.category == "lead_brake")
    xosc_path = export_openscenario(lead_spec, tmp_path / "lead.xosc")
    sroot = ET.parse(xosc_path).getroot()
    assert sroot.tag == "OpenSCENARIO"
    assert sroot.find("Entities") is not None
    assert sroot.find("Storyboard") is not None


def test_control_latency_buffer_fifo():
    buf0 = ControlLatencyBuffer(latency_ms=0, dt=0.05)
    assert buf0.push_and_pop(0.6, 0.1) == (0.6, 0.1)

    buf100 = ControlLatencyBuffer(latency_ms=100, dt=0.05)
    assert buf100.delay_steps == 2
    assert buf100.push_and_pop(0.5, 0.1) == (0.0, 0.0)
    assert buf100.push_and_pop(0.6, 0.2) == (0.0, 0.0)
    assert buf100.push_and_pop(0.7, 0.3) == (0.5, 0.1)
    assert buf100.push_and_pop(0.8, 0.4) == (0.6, 0.2)


def test_agent_lidar_aeb_and_follow_shield():
    img = np.zeros((480, 640, 3), dtype=np.uint8)
    empty_det = lambda _rgb: []
    agent = MiniCarPerceptionAgent(detector=empty_det, cruise_speed=0.65, slow_speed=0.35)

    # Without LiDAR scan -> CRUISE (no regression vs Phase 0)
    dec_no_scan = agent.step(img, dt=0.05)
    assert dec_no_scan.mode == "CRUISE"
    assert dec_no_scan.speed_mps == 0.65

    # Clear LiDAR scan (all 3.0 m) -> CRUISE
    clear_scan = np.full(181, 3.0, dtype=np.float32)
    dec_clear = agent.step(img, dt=0.05, scan_ranges=clear_scan)
    assert dec_clear.mode == "CRUISE"

    # Forward cone obstacle at 1.00 m -> proportional following shield
    follow_scan = np.full(181, 3.0, dtype=np.float32)
    follow_scan[85:96] = 1.00
    dec_follow = agent.step(img, dt=0.05, scan_ranges=follow_scan)
    assert dec_follow.mode == "LIDAR_FOLLOW"
    assert 0.15 < dec_follow.speed_mps < 0.65

    # Close obstacle at 0.50 m -> LIDAR_AEB emergency stop
    aeb_scan = np.full(181, 3.0, dtype=np.float32)
    aeb_scan[88:93] = 0.50
    dec_aeb = agent.step(img, dt=0.05, scan_ranges=aeb_scan)
    assert dec_aeb.mode == "LIDAR_AEB"
    assert dec_aeb.speed_mps == 0.0
    assert Detection.from_yolo_box(YoloBox(0, "hazard", 0.5, 0.5, 0.1, 0.1, 1.0)).class_name == "hazard"


def test_curved_lidar_corridor_ignores_outer_signpost():
    # Hard left turn (steer=0.26 rad -> R ~ 0.98 m): outer right roadside pole straight ahead (angle=0, r=0.65m)
    # falls outside |d_arc| <= 0.16m and must be ignored, while an obstacle at angle=+37.5 deg (beam 90+25=115)
    # sits dead-center on the R=0.98m curving lane corridor and must be detected.
    outer_only = np.full(181, 4.0, dtype=np.float32)
    outer_only[90] = 0.65  # 0 deg dead ahead (tangent)
    assert MiniCarPerceptionAgent.front_lidar_distance(outer_only, steer_rad=0.26) is None

    in_lane = np.full(181, 4.0, dtype=np.float32)
    in_lane[115] = 0.65  # +37.5 deg along the left turn arc
    d_arc = MiniCarPerceptionAgent.front_lidar_distance(in_lane, steer_rad=0.26)
    assert d_arc is not None and d_arc < 0.72
