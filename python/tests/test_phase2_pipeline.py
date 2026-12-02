"""Unit tests for Phase 2 Data Engine (E6), MiniCarGymEnv, IL expert/policy, and ONNX helpers."""

from __future__ import annotations

import importlib.util

import numpy as np
import pytest

from minicar_twin.datagen.mine_failures import (
    box_iou_xywh,
    cluster_failure_conditions,
    match_predictions_to_gt,
    plan_targeted_e6_frames,
)
from minicar_twin.il.expert import PrivilegedExpert
from minicar_twin.il.policy import actions_to_targets, build_il_vec, preprocess_rgb_for_policy, targets_to_cmd
from minicar_twin.infer.onnx_runtime import letterbox_rgb, nms_xywh_numpy
from minicar_twin.paths import LAYOUTS_DIR
from minicar_twin.rl.gym_env import (
    STATE_DIM,
    MiniCarGymEnv,
    PythonKinematicBackend,
    compute_rl_reward,
    downsample_lidar_36,
    extract_state_lidar_vec,
)
from minicar_twin.track import load_layout


def test_e6_failure_matching_clustering_and_plan():
    assert box_iou_xywh((0.5, 0.5, 0.2, 0.2), (0.5, 0.5, 0.2, 0.2)) == pytest.approx(1.0)
    assert box_iou_xywh((0.1, 0.1, 0.1, 0.1), (0.9, 0.9, 0.1, 0.1)) == pytest.approx(0.0)

    gt = [(0, 0.5, 0.5, 0.1, 0.12), (2, 0.7, 0.5, 0.08, 0.07)]
    preds = [(0, 0.90, 0.5, 0.5, 0.1, 0.12), (3, 0.80, 0.2, 0.5, 0.05, 0.05)]  # 1 FN (cls 2), 1 FP (cls 3)
    rec = match_predictions_to_gt(gt, preds)
    assert rec["is_hard"]
    assert rec["fn_classes"] == ["sign_stop"]
    assert rec["fp_classes"] == ["hazard"]
    rec["exposure_ev"] = 13.1
    rec["cam_pitch_deg"] = 18.0

    summary = cluster_failure_conditions([rec])
    assert summary["hard_frames"] == 1
    assert summary["by_class"]["sign_stop"] == 1
    assert summary["by_ev"]["dark_high_ev"] == 1

    plan = plan_targeted_e6_frames(summary, count=30, seed=606)
    assert len(plan) == 30
    assert all(cfg["layout_id"] == "ring" for cfg in plan)


def test_pure_numpy_rl_features_and_rewards():
    scan = np.full(181, 3.0, dtype=np.float32)
    scan[90] = 0.60
    bins = downsample_lidar_36(scan, max_range=6.0)
    assert bins.shape == (36,)
    assert bins.min() == pytest.approx(0.10, abs=1e-5)

    road = load_layout(LAYOUTS_DIR / "ring.json").road("main").road
    p = road.pose_at(1.0).offset(-0.20)
    vec = extract_state_lidar_vec(x=p.x, y=p.y, yaw=p.heading, speed=0.5, prev_steer=0.0, road=road, scan_ranges=scan)
    assert vec.shape == (STATE_DIM,)
    assert np.all(np.isfinite(vec))

    r_naive = compute_rl_reward(0.03, 0.25, 4.0, 2.0, 0.50, False, False, mode="naive")
    r_shaped = compute_rl_reward(0.03, 0.25, 4.0, 2.0, 0.50, False, False, mode="shaped")
    assert r_shaped < r_naive  # shaped penalizes lat_err, steer_rate, accel, close obstacle


def test_privileged_expert_and_onnx_helpers():
    road = load_layout(LAYOUTS_DIR / "chicane.json").road("main").road
    expert = PrivilegedExpert(road)
    p = road.pose_at(0.5).offset(-0.20)

    spd, str_rad, mode = expert.act(x=p.x, y=p.y, yaw=p.heading, scan_ranges=np.full(181, 4.0, dtype=np.float32))
    assert mode == "EXPERT_CRUISE" and spd > 0.3

    blocked = np.full(181, 4.0, dtype=np.float32)
    blocked[88:93] = 0.45
    spd_stop, _, mode_stop = expert.act(x=p.x, y=p.y, yaw=p.heading, scan_ranges=blocked)
    assert mode_stop == "EXPERT_AEB" and spd_stop == 0.0

    rgb = np.zeros((480, 640, 3), dtype=np.uint8)
    chw = preprocess_rgb_for_policy(rgb)
    assert chw.shape == (3, 60, 80)
    assert build_il_vec(blocked, 0.4, 0.05).shape == (38,)
    assert targets_to_cmd(actions_to_targets(0.5, -0.2))[0] == pytest.approx(0.5, abs=1e-4)

    lb, scale, px, py = letterbox_rgb(rgb, target_size=480)
    assert lb.shape == (1, 3, 480, 480)
    assert scale == pytest.approx(0.75)
    assert py == pytest.approx(60.0)
    keep = nms_xywh_numpy(
        np.array([[100.0, 100.0, 20.0, 20.0], [101.0, 101.0, 20.0, 20.0], [300.0, 300.0, 20.0, 20.0]]),
        np.array([0.9, 0.7, 0.8]),
        np.array([0, 0, 1]),
    )
    assert keep == [0, 2]


def test_gym_env_and_python_backend():
    backend = PythonKinematicBackend(track_id="ring")
    st, scan, rgb = backend.reset(seed=11)
    assert scan.shape == (181,) and rgb.shape == (60, 80, 3) and st.progress_m == 0.0

    if importlib.util.find_spec("gymnasium") is None:
        pytest.skip("gymnasium optional dependency not installed")

    from gymnasium.utils.env_checker import check_env

    for mode in ("state_lidar", "vision_lidar"):
        env = MiniCarGymEnv(obs_mode=mode, backend="python", max_steps=30)
        check_env(env, skip_render_check=True)
        obs, _ = env.reset(seed=7)
        obs2, rew, term, trunc, info = env.step(np.array([0.5, 0.0], dtype=np.float32))
        assert isinstance(rew, float) and "progress_m" in info and not (term and trunc)
        assert obs2 is not None and obs is not None
