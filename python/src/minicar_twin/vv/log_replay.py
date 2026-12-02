"""P3-2: Log-to-Sim recorder & deterministic SQLite (.db3 rosbag2-schema) / JSONL replay."""

from __future__ import annotations

import argparse
from contextlib import nullcontext
import json
from pathlib import Path
import sqlite3
from typing import Any

import numpy as np

from minicar_twin.drive.agent import MiniCarPerceptionAgent
from minicar_twin.drive.run_e4 import DEFAULT_WEIGHTS, make_yolo_detector
from minicar_twin.paths import LAYOUTS_DIR, REPO_ROOT
from minicar_twin.rl.gym_env import build_ue_scenario_json
from minicar_twin.track import load_layout
from minicar_twin.track.geometry import wrap_angle
from minicar_twin.ue_runner import launch_ue_lockstep
from twin_common.lockstep import TwinLockstepClient, unpack_scan_ranges


def write_episode_db3(log: dict[str, Any], db3_path: Path) -> Path:
    """Write episode header, /cmd_vel, /odom, and /imu records to a rosbag2-compatible SQLite .db3."""
    db3_path.parent.mkdir(parents=True, exist_ok=True)
    if db3_path.exists():
        db3_path.unlink()

    con = sqlite3.connect(str(db3_path))
    try:
        cur = con.cursor()
        cur.execute("CREATE TABLE topics (id INTEGER PRIMARY KEY, name TEXT NOT NULL, type TEXT NOT NULL, serialization_format TEXT NOT NULL, offered_qos_profiles TEXT)")
        cur.execute("CREATE TABLE messages (id INTEGER PRIMARY KEY, topic_id INTEGER NOT NULL, timestamp INTEGER NOT NULL, data BLOB NOT NULL)")

        topics = [
            (1, "/sim/reset_header", "std_msgs/msg/String", "json", ""),
            (2, "/cmd_vel", "geometry_msgs/msg/Twist", "json", ""),
            (3, "/odom", "nav_msgs/msg/Odometry", "json", ""),
            (4, "/imu", "sensor_msgs/msg/Imu", "json", ""),
        ]
        cur.executemany("INSERT INTO topics VALUES (?, ?, ?, ?, ?)", topics)

        header_bytes = json.dumps(log["header"]).encode("utf-8")
        cur.execute("INSERT INTO messages (topic_id, timestamp, data) VALUES (?, ?, ?)", (1, 0, header_bytes))

        for step in log["steps"]:
            ts_ns = int(round(float(step["sim_time"]) * 1e9))
            cmd_blob = json.dumps({"speed_mps": step["cmd_speed"], "steer_rad": step["cmd_steer"], "num_steps": step.get("num_steps", 10)}).encode("utf-8")
            odom_blob = json.dumps({"x": step["x"], "y": step["y"], "yaw": step["yaw"], "speed": step["speed"]}).encode("utf-8")
            imu_blob = json.dumps({"imu_ax": step.get("imu_ax", 0.0), "imu_ay": step.get("imu_ay", 0.0), "imu_yaw_rate": step.get("imu_yaw_rate", 0.0)}).encode("utf-8")
            cur.execute("INSERT INTO messages (topic_id, timestamp, data) VALUES (?, ?, ?)", (2, ts_ns, cmd_blob))
            cur.execute("INSERT INTO messages (topic_id, timestamp, data) VALUES (?, ?, ?)", (3, ts_ns, odom_blob))
            cur.execute("INSERT INTO messages (topic_id, timestamp, data) VALUES (?, ?, ?)", (4, ts_ns, imu_blob))
        con.commit()
    finally:
        con.close()
    return db3_path


def write_episode_jsonl(log: dict[str, Any], jsonl_path: Path) -> Path:
    jsonl_path.parent.mkdir(parents=True, exist_ok=True)
    lines = [json.dumps({"type": "header", **log["header"]})]
    for s in log["steps"]:
        lines.append(json.dumps({"type": "step", **s}))
    jsonl_path.write_text("\n".join(lines) + "\n", encoding="utf-8")
    return jsonl_path


def load_episode_log(path: Path) -> dict[str, Any]:
    """Load recorded Log-to-Sim episode from either SQLite (.db3) or .jsonl."""
    if path.suffix.lower() == ".db3":
        con = sqlite3.connect(str(path))
        try:
            cur = con.cursor()
            topic_map = {row[1]: row[0] for row in cur.execute("SELECT id, name FROM topics").fetchall()}
            hdr_row = cur.execute("SELECT data FROM messages WHERE topic_id = ? LIMIT 1", (topic_map["/sim/reset_header"],)).fetchone()
            assert hdr_row is not None
            header = json.loads(bytes(hdr_row[0]).decode("utf-8"))

            cmds = cur.execute("SELECT timestamp, data FROM messages WHERE topic_id = ? ORDER BY id ASC", (topic_map["/cmd_vel"],)).fetchall()
            odoms = cur.execute("SELECT timestamp, data FROM messages WHERE topic_id = ? ORDER BY id ASC", (topic_map["/odom"],)).fetchall()
            steps: list[dict[str, Any]] = []
            for (ts_ns, c_blob), (_, o_blob) in zip(cmds, odoms):
                c = json.loads(bytes(c_blob).decode("utf-8"))
                o = json.loads(bytes(o_blob).decode("utf-8"))
                steps.append(
                    {
                        "sim_time": float(ts_ns) * 1e-9,
                        "cmd_speed": float(c["speed_mps"]),
                        "cmd_steer": float(c["steer_rad"]),
                        "num_steps": int(c.get("num_steps", 10)),
                        "x": float(o["x"]),
                        "y": float(o["y"]),
                        "yaw": float(o["yaw"]),
                        "speed": float(o["speed"]),
                    }
                )
            return {"header": header, "steps": steps}
        finally:
            con.close()

    header = {}
    steps = []
    for line in path.read_text(encoding="utf-8").splitlines():
        if not line.strip():
            continue
        obj = json.loads(line)
        if obj.get("type") == "header":
            header = {k: v for k, v in obj.items() if k != "type"}
        elif obj.get("type") == "step":
            steps.append({k: v for k, v in obj.items() if k != "type"})
    return {"header": header, "steps": steps}


def record_live_episode(client: TwinLockstepClient, detector: Any, *, steps: int = 120, seed: int = 815) -> dict[str, Any]:
    road = load_layout(LAYOUTS_DIR / "chicane.json").road("main").road
    scen_obj = json.loads(build_ue_scenario_json("lead_slow", seed, target_distance_m=8.0, start_s=0.35, road_length=road.length))
    scen_obj["use_dynamic_bicycle"] = True
    scen_obj["road_friction_mu"] = 0.55
    scen_json = json.dumps(scen_obj)

    header = {
        "seed": seed,
        "layout_id": "chicane",
        "style_id": "holdout",
        "traffic_light_state": "green",
        "hazard_enabled": False,
        "start_s": 0.35,
        "lateral_offset_m": -0.20,
        "yaw_offset_rad": 0.0,
        "scenario_json": scen_json,
    }
    obs = client.reset_episode(**header)
    agent = MiniCarPerceptionAgent(detector=detector)
    rec_steps: list[dict[str, Any]] = []

    for _ in range(steps):
        rgb = np.frombuffer(obs.img_rgb, dtype=np.uint8).reshape(obs.img_height, obs.img_width, 3)
        scan = np.asarray(unpack_scan_ranges(obs), dtype=np.float32) if obs.scan_count > 0 else None
        dec = agent.step(rgb, dt=0.05, scan_ranges=scan)
        obs = client.step_and_observe(dec.speed_mps, dec.steer_rad, num_steps=10, capture_camera=True, capture_scan=True)
        m = json.loads(obs.metrics_json) if obs.metrics_json else {}
        rec_steps.append(
            {
                "sim_time": round(float(obs.sim_time), 4),
                "cmd_speed": float(dec.speed_mps),
                "cmd_steer": float(dec.steer_rad),
                "num_steps": 10,
                "x": float(obs.x),
                "y": float(obs.y),
                "yaw": float(obs.yaw),
                "speed": float(obs.speed),
                "imu_ax": float(m.get("imu_ax", 0.0)),
                "imu_ay": float(m.get("imu_ay", 0.0)),
                "imu_yaw_rate": float(m.get("imu_yaw_rate", 0.0)),
            }
        )
        if obs.collision or obs.off_track:
            break

    return {"header": header, "steps": rec_steps}


def replay_log_in_sim(client: TwinLockstepClient, log: dict[str, Any]) -> dict[str, Any]:
    hdr = log["header"]
    client.reset_episode(
        seed=int(hdr["seed"]),
        layout_id=str(hdr["layout_id"]),
        style_id=str(hdr["style_id"]),
        traffic_light_state=str(hdr.get("traffic_light_state", "green")),
        hazard_enabled=bool(hdr.get("hazard_enabled", False)),
        start_s=float(hdr["start_s"]),
        lateral_offset_m=float(hdr["lateral_offset_m"]),
        yaw_offset_rad=float(hdr.get("yaw_offset_rad", 0.0)),
        scenario_json=str(hdr.get("scenario_json", "")),
    )
    max_pos_err = 0.0
    max_yaw_err = 0.0
    for s in log["steps"]:
        obs = client.step_and_observe(
            speed_mps=float(s["cmd_speed"]),
            steer_rad=float(s["cmd_steer"]),
            num_steps=int(s.get("num_steps", 10)),
            capture_camera=False,
            capture_scan=False,
        )
        max_pos_err = max(max_pos_err, float(np.hypot(obs.x - float(s["x"]), obs.y - float(s["y"]))))
        max_yaw_err = max(max_yaw_err, abs(wrap_angle(obs.yaw - float(s["yaw"]))))

    return {
        "steps_replayed": len(log["steps"]),
        "max_pos_err_m": round(max_pos_err, 9),
        "max_yaw_err_rad": round(max_yaw_err, 9),
        "bit_exact": bool(max_pos_err <= 1e-9 and max_yaw_err <= 1e-9),
    }


def main() -> None:
    parser = argparse.ArgumentParser(description="Record live episode to .db3/.jsonl and verify Log-to-Sim replay.")
    parser.add_argument("--launch-ue", action="store_true")
    parser.add_argument("--address", default="127.0.0.1:50071")
    parser.add_argument("--port", type=int, default=50071)
    parser.add_argument("--steps", type=int, default=120)
    args = parser.parse_args()

    out_dir = REPO_ROOT / "results" / "p3"
    out_dir.mkdir(parents=True, exist_ok=True)
    det = make_yolo_detector(DEFAULT_WEIGHTS, conf_thresh=0.35, device="cpu") if DEFAULT_WEIGHTS.exists() else (lambda _x: [])

    ctx = launch_ue_lockstep(port=args.port, log_name="MiniCarLogReplay.log") if args.launch_ue else nullcontext(args.address)
    with ctx as addr:
        client = TwinLockstepClient(address=addr, timeout=20.0)
        client.wait_until_ready(timeout=60.0)

        recorded = record_live_episode(client, det, steps=args.steps)
        db3_path = write_episode_db3(recorded, out_dir / "sample_episode.db3")
        write_episode_jsonl(recorded, out_dir / "sample_episode.jsonl")

        reloaded = load_episode_log(db3_path)
        replay_stats = replay_log_in_sim(client, reloaded)

    report = {
        "db3_file": str(db3_path.relative_to(REPO_ROOT)),
        "recorded_steps": len(recorded["steps"]),
        "replay_verification": replay_stats,
    }
    (out_dir / "log_replay_report.json").write_text(json.dumps(report, indent=2), encoding="utf-8")
    md = [
        "# Phase 3 P3-2: Log-to-Sim `.db3` Recording & Deterministic Replay",
        "",
        f"- **Bag File:** `{report['db3_file']}` (`{report['recorded_steps']}` steps, `chicane/holdout`, `use_dynamic_bicycle=true`, `mu=0.55`)",
        f"- **Replay Verification:** `{replay_stats['steps_replayed']}` steps, `max_pos_err_m = {replay_stats['max_pos_err_m']:.9f}`, `max_yaw_err_rad = {replay_stats['max_yaw_err_rad']:.9f}`, `bit_exact = {replay_stats['bit_exact']}`",
    ]
    (out_dir / "log_replay_summary.md").write_text("\n".join(md) + "\n", encoding="utf-8")
    print(json.dumps(report, indent=2), flush=True)


if __name__ == "__main__":
    main()
