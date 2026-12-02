"""Unit tests for the perception + stop FSM driving agent."""

import numpy as np

from minicar_twin.drive.agent import Detection, MiniCarPerceptionAgent


def _blank_lane() -> np.ndarray:
    img = np.full((480, 640, 3), (60, 62, 65), dtype=np.uint8)
    img[240:380, 114:126] = (225, 180, 50)
    img[240:380, 514:526] = (230, 232, 235)
    return img


def test_agent_stops_for_red_light_and_resumes_on_green():
    frame = _blank_lane()
    state = {"light": "red"}

    def fake_det(_rgb):
        return [Detection(f"traffic_light_{state['light']}", 0.9, 0.72, 0.25, 0.08, 0.11)]

    agent = MiniCarPerceptionAgent(fake_det)
    d1 = agent.step(frame, 0.05)
    assert d1.mode == "RED_LIGHT_WAIT"
    assert d1.speed_mps == 0.0

    state["light"] = "green"
    d2 = agent.step(frame, 0.05)
    assert d2.mode == "CRUISE"
    assert d2.speed_mps > 0.0


def test_agent_dwells_at_stop_sign_then_releases():
    frame = _blank_lane()

    def fake_det(_rgb):
        return [Detection("sign_stop", 0.9, 0.72, 0.25, 0.09, 0.165)]

    agent = MiniCarPerceptionAgent(fake_det)
    for _ in range(5):
        d = agent.step(frame, 0.05)
        assert d.mode == "STOP_SIGN_DWELL"
        assert d.speed_mps == 0.0

    # After 0.60 s total dwell -> clears stop sign
    for _ in range(13):
        d = agent.step(frame, 0.05)
    assert d.mode in ("STOP_SIGN_GO", "CRUISE")
    assert d.speed_mps > 0.0


def test_agent_arms_stop_sign_and_dwells_after_fov_clipping():
    frame = _blank_lane()
    visible = {"flag": True}

    def fake_det(_rgb):
        if visible["flag"]:
            # h=0.085 -> d_cam ≈ 1.38 m, d_rear ≈ 1.72 m (approaching)
            return [Detection("sign_stop", 0.9, 0.72, 0.15, 0.06, 0.085)]
        return []

    agent = MiniCarPerceptionAgent(fake_det, slow_speed=0.40)
    d1 = agent.step(frame, 0.05)
    assert d1.mode == "STOP_SIGN_APPROACH"
    assert d1.speed_mps > 0.0

    # Sign clips out of top FOV; agent creeps ~0.70 m and enters STOP_SIGN_DWELL inside window
    visible["flag"] = False
    modes = []
    for _ in range(52):
        d = agent.step(frame, 0.05)
        modes.append(d.mode)
    assert "STOP_SIGN_DWELL" in modes
    assert "STOP_SIGN_GO" in modes or "CRUISE" in modes
