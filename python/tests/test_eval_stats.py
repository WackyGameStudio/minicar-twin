"""Unit tests for R1 rollout comparison and L1 latency summary helpers."""

import pytest

from minicar_twin.eval.bench_r1_l1 import compare_rollouts, summarize_latency_ms


def test_summarize_latency_ms():
    stats = summarize_latency_ms([1.0, 2.0, 3.0, 4.0, 10.0])
    assert stats["count"] == 5
    assert stats["mean"] == pytest.approx(4.0, abs=1e-6)
    assert stats["p50"] == pytest.approx(3.0, abs=1e-6)
    assert stats["max"] == pytest.approx(10.0, abs=1e-6)
    assert stats["p95"] >= stats["p50"]


def test_compare_rollouts_identical_and_render_variance():
    base = [
        {"x": 0.0, "y": 0.0, "yaw": 0.0, "frame_sha256": "aaa"},
        {"x": 0.5, "y": 0.1, "yaw": 0.05, "frame_sha256": "bbb"},
    ]
    res_ok = compare_rollouts([base, [dict(s) for s in base], [dict(s) for s in base]])
    assert res_ok["passed"] is True
    assert res_ok["physics_deterministic"] is True
    assert res_ok["frame_bit_exact"] is True
    assert res_ok["frame_hash_match_rate"] == 1.0
    assert res_ok["max_pos_err_m"] == 0.0
    assert res_ok["max_yaw_err_rad"] == 0.0

    # Bit-exact physics with minor TSR/TAA render difference
    taa_trial = [
        {"x": 0.0, "y": 0.0, "yaw": 0.0, "frame_sha256": "aaa2", "abs_diff_mean": 0.5, "abs_diff_max": 30},
        {"x": 0.5, "y": 0.1, "yaw": 0.05, "frame_sha256": "bbb2", "abs_diff_mean": 0.6, "abs_diff_max": 42},
    ]
    res_taa = compare_rollouts([base, taa_trial])
    assert res_taa["passed"] is True
    assert res_taa["physics_deterministic"] is True
    assert res_taa["frame_bit_exact"] is False
    assert res_taa["mean_frame_abs_diff"] == pytest.approx(0.55, abs=1e-4)
    assert res_taa["max_frame_abs_diff"] == 42

    perturbed = [dict(base[0]), {"x": 0.503, "y": 0.104, "yaw": 0.06, "frame_sha256": "ccc"}]
    res_fail = compare_rollouts([base, perturbed])
    assert res_fail["passed"] is False
    assert res_fail["physics_deterministic"] is False
    assert res_fail["frame_bit_exact"] is False
    assert res_fail["frame_hash_match_rate"] == 0.5
    assert res_fail["max_pos_err_m"] == pytest.approx(0.005, abs=1e-6)
    assert res_fail["max_yaw_err_rad"] == pytest.approx(0.01, abs=1e-6)
