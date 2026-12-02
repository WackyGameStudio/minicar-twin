"""P2-4: Online PPO RL (Naive vs Shaped Reward) on -nullrhi State+LiDAR & unseen chicane eval."""

from __future__ import annotations

import argparse
from contextlib import nullcontext
import json
from pathlib import Path
import time
from typing import Any

import numpy as np
from PIL import Image

from minicar_twin.paths import DATA_DIR, LAYOUTS_DIR, REPO_ROOT
from minicar_twin.rl.gym_env import MiniCarGymEnv, build_ue_scenario_json
from minicar_twin.track import load_layout
from minicar_twin.ue_runner import launch_ue_lockstep
from twin_common.lockstep import TwinLockstepClient


def _benchmark_nullrhi_env(env: MiniCarGymEnv, steps: int = 300) -> dict[str, Any]:
    obs, _ = env.reset(seed=77)
    t0 = time.perf_counter()
    done = False
    for i in range(steps):
        if done:
            obs, _ = env.reset(seed=77 + i)
        act = np.array([0.4, 0.08 * np.sin(0.1 * i)], dtype=np.float32)
        obs, _r, term, trunc, _info = env.step(act)
        done = term or trunc
    elapsed = max(1e-6, time.perf_counter() - t0)
    sps = float(steps / elapsed)
    return {
        "steps": steps,
        "elapsed_s": round(elapsed, 3),
        "steps_per_sec": round(sps, 2),
        "realtime_factor_20hz": round(sps / 20.0, 2),
        "obs_shape": list(np.asarray(obs).shape),
    }


def _eval_ppo_zero_shot_chicane(client: TwinLockstepClient, model: Any, name: str) -> list[dict[str, Any]]:
    env = MiniCarGymEnv(
        track_id="chicane",
        style_id="holdout",
        obs_mode="state_lidar",
        backend="ue5",
        client=client,
        reward_mode="shaped",
        scenario_mode="static",
        max_steps=260,
        target_distance_m=8.0,
        randomize_reset=False,
    )
    road = load_layout(LAYOUTS_DIR / "chicane.json").road("main").road
    rows: list[dict[str, Any]] = []
    for idx, smode in enumerate(("static", "lead_slow", "pedestrian_cross", "cut_in")):
        ep_seed = 900 + idx
        scen_json = build_ue_scenario_json(smode, ep_seed, target_distance_m=8.0, start_s=0.35, road_length=road.length)
        obs, _ = env.reset(seed=ep_seed, options={"start_s": 0.35, "lateral_offset_m": -0.20, "scenario_json": scen_json})
        lat_errs: list[float] = []
        last_info: dict[str, Any] = {}
        ep_ret = 0.0
        for _ in range(260):
            action, _ = model.predict(obs, deterministic=True)
            obs, rew, term, trunc, info = env.step(action)
            ep_ret += float(rew)
            lat_errs.append(float(info.get("lat_err", 0.0)))
            last_info = info
            if term or trunc:
                break
        rows.append(
            {
                "policy": name,
                "track": "chicane",
                "scenario": smode,
                "episode_return": round(ep_ret, 3),
                "driving_score": round(float(last_info.get("driving_score", 0.0)), 4),
                "route_completion": round(float(last_info.get("route_completion", 0.0)), 4),
                "collisions": int(bool(last_info.get("collision", False))),
                "off_track": int(bool(last_info.get("off_track", False))),
                "mean_lat_err_m": round(float(np.mean(lat_errs)) if lat_errs else 0.0, 4),
                "max_lat_err_m": round(float(np.max(lat_errs)) if lat_errs else 0.0, 4),
                "max_abs_jerk": round(float(last_info.get("max_abs_jerk", 0.0)), 2),
            }
        )
    return rows


def _save_ppo_chart(summary: dict[str, dict[str, float]], out_path: Path) -> None:
    out_path.parent.mkdir(parents=True, exist_ok=True)
    labels = ["Driving Score", "Route Comp", "Mean Lat Err (x10 cm)", "Norm Jerk (/1000)"]
    naive_vals = [
        summary["ppo_naive"]["mean_driving_score"],
        summary["ppo_naive"]["mean_route_completion"],
        min(1.5, summary["ppo_naive"]["mean_lat_err_m"] * 10.0),
        min(1.5, summary["ppo_naive"]["mean_max_abs_jerk"] / 1000.0),
    ]
    shaped_vals = [
        summary["ppo_shaped"]["mean_driving_score"],
        summary["ppo_shaped"]["mean_route_completion"],
        min(1.5, summary["ppo_shaped"]["mean_lat_err_m"] * 10.0),
        min(1.5, summary["ppo_shaped"]["mean_max_abs_jerk"] / 1000.0),
    ]
    try:
        import matplotlib

        matplotlib.use("Agg")
        import matplotlib.pyplot as plt

        x = np.arange(len(labels))
        w = 0.34
        fig, ax = plt.subplots(figsize=(8.0, 4.4), dpi=140)
        b1 = ax.bar(x - w / 2, naive_vals, w, label="PPO-Naive (sparse reward)", color="#e6550d")
        b2 = ax.bar(x + w / 2, shaped_vals, w, label="PPO-Shaped (lane + comfort + safety)", color="#3182bd")
        ax.set_title("Phase 2 P2-4: Reward Hacking Ablation (Zero-Shot Unseen chicane)")
        ax.set_xticks(x)
        ax.set_xticklabels(labels)
        ax.set_ylim(0.0, 1.35)
        ax.grid(axis="y", linestyle="--", alpha=0.4)
        ax.legend()
        for bars in (b1, b2):
            for bar in bars:
                h = bar.get_height()
                ax.annotate(f"{h:.3f}", xy=(bar.get_x() + bar.get_width() / 2, h), xytext=(0, 3), textcoords="offset points", ha="center", va="bottom", fontsize=8)
        fig.tight_layout()
        fig.savefig(out_path)
        plt.close(fig)
        return
    except ImportError:
        pass

    Image.new("RGB", (600, 360), (255, 255, 255)).save(out_path)


def main() -> None:
    from stable_baselines3 import PPO

    parser = argparse.ArgumentParser(description="Train Naive vs Shaped PPO on -nullrhi State+LiDAR env.")
    parser.add_argument("--launch-ue", action="store_true")
    parser.add_argument("--address", default="127.0.0.1:50071")
    parser.add_argument("--port", type=int, default=50071)
    parser.add_argument("--pretrain-steps", type=int, default=80000)
    parser.add_argument("--timesteps", type=int, default=20480)
    parser.add_argument("--seed", type=int, default=42)
    args = parser.parse_args()

    out_dir = REPO_ROOT / "results" / "rl"
    out_dir.mkdir(parents=True, exist_ok=True)
    models_dir = DATA_DIR / "models"
    models_dir.mkdir(parents=True, exist_ok=True)

    trained_models: dict[str, PPO] = {}
    train_meta: dict[str, dict[str, Any]] = {}

    for reward_mode in ("naive", "shaped"):
        name = f"ppo_{reward_mode}"
        print(f"[RL 1/3] Pretraining {name} for {args.pretrain_steps} steps in PythonKinematicBackend (mirror=0.5)...", flush=True)
        py_env = MiniCarGymEnv(
            track_id="ring",
            obs_mode="state_lidar",
            backend="python",
            reward_mode=reward_mode,
            scenario_mode="mixed",
            max_steps=260,
            target_distance_m=10.0,
            randomize_reset=True,
            mirror_prob=0.5,
        )
        t_pre = time.perf_counter()
        model = PPO(
            "MlpPolicy",
            py_env,
            policy_kwargs={"net_arch": [128, 128]},
            learning_rate=3e-4,
            n_steps=2048,
            batch_size=128,
            n_epochs=10,
            gamma=0.99,
            gae_lambda=0.95,
            ent_coef=0.002,
            seed=args.seed,
            device="cpu",
            verbose=0,
        )
        model.learn(total_timesteps=args.pretrain_steps)
        pre_s = time.perf_counter() - t_pre
        trained_models[name] = model
        train_meta[name] = {
            "pretrain_steps": args.pretrain_steps,
            "pretrain_wall_s": round(pre_s, 2),
        }
        print(f"  {name} pretrain finished in {pre_s:.1f}s ({args.pretrain_steps / max(1e-6, pre_s):.1f} fps)", flush=True)

    ctx = launch_ue_lockstep(port=args.port, log_name="MiniCarRLNullRhi.log", nullrhi=True) if args.launch_ue else nullcontext(args.address)
    with ctx as addr:
        client = TwinLockstepClient(address=addr, timeout=20.0)
        client.wait_until_ready(timeout=60.0)

        bench_env = MiniCarGymEnv(track_id="ring", obs_mode="state_lidar", backend="ue5", client=client)
        env_bench = _benchmark_nullrhi_env(bench_env, steps=300)
        (out_dir / "env_bench.json").write_text(json.dumps(env_bench, indent=2), encoding="utf-8")
        print(f"[RL 2/3] -nullrhi State+LiDAR throughput: {env_bench}", flush=True)

        for reward_mode in ("naive", "shaped"):
            name = f"ppo_{reward_mode}"
            print(f"[RL 2/3] Fine-tuning {name} for {args.timesteps} steps in live UE5 -nullrhi...", flush=True)
            train_env = MiniCarGymEnv(
                track_id="ring",
                obs_mode="state_lidar",
                backend="ue5",
                client=client,
                reward_mode=reward_mode,
                scenario_mode="random",
                max_steps=260,
                target_distance_m=10.0,
                randomize_reset=True,
                mirror_prob=0.5,
            )
            model = trained_models[name]
            model.learning_rate = 1e-4
            model.set_env(train_env)
            t0 = time.perf_counter()
            model.learn(total_timesteps=args.timesteps, reset_num_timesteps=False)
            wall_s = time.perf_counter() - t0
            model.save(models_dir / f"{name}.zip")
            train_meta[name].update(
                {
                    "ue5_finetune_steps": args.timesteps,
                    "ue5_wall_s": round(wall_s, 2),
                    "ue5_train_fps": round(args.timesteps / max(1e-6, wall_s), 2),
                }
            )
            print(f"  {name} UE5 fine-tune finished in {wall_s:.1f}s ({train_meta[name]['ue5_train_fps']} fps)", flush=True)

        print("[RL 3/3] Evaluating zero-shot transfer on unseen chicane...", flush=True)
        eval_rows: list[dict[str, Any]] = []
        eval_rows.extend(_eval_ppo_zero_shot_chicane(client, trained_models["ppo_naive"], "ppo_naive"))
        eval_rows.extend(_eval_ppo_zero_shot_chicane(client, trained_models["ppo_shaped"], "ppo_shaped"))

    summary: dict[str, dict[str, float]] = {}
    for name in ("ppo_naive", "ppo_shaped"):
        prows = [r for r in eval_rows if r["policy"] == name]
        summary[name] = {
            "mean_driving_score": round(float(np.mean([r["driving_score"] for r in prows])), 4),
            "mean_route_completion": round(float(np.mean([r["route_completion"] for r in prows])), 4),
            "mean_lat_err_m": round(float(np.mean([r["mean_lat_err_m"] for r in prows])), 4),
            "mean_max_abs_jerk": round(float(np.mean([r["max_abs_jerk"] for r in prows])), 2),
            "collisions": int(sum(r["collisions"] for r in prows)),
            "off_track": int(sum(r["off_track"] for r in prows)),
        }

    payload = {
        "env_bench": env_bench,
        "training": train_meta,
        "summary_chicane_zero_shot": summary,
        "scenarios": eval_rows,
    }
    (out_dir / "ppo_results.json").write_text(json.dumps(payload, indent=2), encoding="utf-8")
    _save_ppo_chart(summary, REPO_ROOT / "docs" / "images" / "rl_reward_ablation.png")

    md = [
        "# Phase 2 P2-4: Online PPO RL (-nullrhi State+LiDAR) & Reward Hacking Ablation",
        "",
        f"- **UE5 `-nullrhi` Throughput:** `{env_bench['steps_per_sec']} steps/s` (`{env_bench['realtime_factor_20hz']}x` real-time @ 20 Hz)",
        "",
        "## Zero-Shot Evaluation on Unseen `chicane` (4 Dynamic/Static Scenarios)",
        "",
        "| Policy | Mean Driving Score | Mean Route Completion | Mean Lat Err (m) | Mean Max Jerk | Collisions | Off-Track |",
        "|---|---:|---:|---:|---:|---:|---:|",
    ]
    for name, st in summary.items():
        md.append(
            f"| `{name}` | {st['mean_driving_score']:.4f} | {st['mean_route_completion']:.4f} | {st['mean_lat_err_m']:.4f} | {st['mean_max_abs_jerk']:.2f} | {st['collisions']} | {st['off_track']} |"
        )
    (out_dir / "summary.md").write_text("\n".join(md) + "\n", encoding="utf-8")
    print(json.dumps(summary, indent=2), flush=True)


if __name__ == "__main__":
    main()
