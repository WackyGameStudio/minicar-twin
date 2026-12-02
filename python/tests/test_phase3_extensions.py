"""Unit tests for Phase 3 extensions: dynamic friction JSON, Log-to-Sim .db3/.jsonl, and A4 checkerboard calibration."""

from __future__ import annotations

import importlib.util
import json
import xml.etree.ElementTree as ET

import pytest

from minicar_twin.datagen.calibrate_camera import generate_checkerboard_svg, run_synthetic_calibration_check
from minicar_twin.eval.wet_road_eval import build_friction_scenario_json
from minicar_twin.vv.log_replay import load_episode_log, write_episode_db3, write_episode_jsonl


def test_wet_road_friction_scenario_json():
    payload = json.loads(build_friction_scenario_json(0.35, use_dynamic=True, target_distance_m=10.0))
    assert payload["use_dynamic_bicycle"] is True
    assert payload["road_friction_mu"] == pytest.approx(0.35)
    assert payload["target_distance_m"] == pytest.approx(10.0)


def test_log_replay_db3_and_jsonl_roundtrip(tmp_path):
    sample_log = {
        "header": {
            "seed": 42,
            "layout_id": "ring",
            "style_id": "default",
            "traffic_light_state": "green",
            "hazard_enabled": False,
            "start_s": 0.35,
            "lateral_offset_m": -0.20,
            "yaw_offset_rad": 0.0,
            "scenario_json": '{"use_dynamic_bicycle": true, "road_friction_mu": 0.55}',
        },
        "steps": [
            {"sim_time": 0.05, "cmd_speed": 0.5, "cmd_steer": 0.1, "num_steps": 10, "x": -1.6, "y": -2.2, "yaw": 0.01, "speed": 0.1, "imu_ax": 2.0, "imu_ay": 0.02, "imu_yaw_rate": 0.04},
            {"sim_time": 0.10, "cmd_speed": 0.6, "cmd_steer": -0.05, "num_steps": 10, "x": -1.55, "y": -2.2, "yaw": 0.0, "speed": 0.2, "imu_ax": 2.0, "imu_ay": -0.01, "imu_yaw_rate": -0.04},
        ],
    }

    db3_path = write_episode_db3(sample_log, tmp_path / "ep.db3")
    from_db3 = load_episode_log(db3_path)
    assert from_db3["header"]["layout_id"] == "ring"
    assert len(from_db3["steps"]) == 2
    assert from_db3["steps"][1]["cmd_steer"] == pytest.approx(-0.05)

    jsonl_path = write_episode_jsonl(sample_log, tmp_path / "ep.jsonl")
    from_jsonl = load_episode_log(jsonl_path)
    assert from_jsonl["header"]["seed"] == 42
    assert from_jsonl["steps"][0]["x"] == pytest.approx(-1.6)


def test_checkerboard_svg_and_synthetic_calibration(tmp_path):
    svg_path = generate_checkerboard_svg(tmp_path / "board.svg")
    root = ET.parse(svg_path).getroot()
    assert root.attrib["width"] == "210.0mm"
    assert root.attrib["height"] == "297.0mm"

    if importlib.util.find_spec("cv2") is None:
        pytest.skip("opencv-python optional dependency not installed")

    res = run_synthetic_calibration_check()
    assert res["frames_used"] == 12
    assert res["rms_reproj_err_px"] < 0.5
    assert abs(res["fx"] - 320.0) < 15.0
    assert res["distortion_coeffs"][0] < 0.0
