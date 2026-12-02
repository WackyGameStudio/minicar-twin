"""Train Pure BC vs DAgger policies and run 3-way closed-loop eval (Modular vs BC vs DAgger)."""

from __future__ import annotations

import argparse
from contextlib import nullcontext
import json
from pathlib import Path
from typing import Any

import numpy as np
from PIL import Image

from minicar_twin.drive.agent import MiniCarPerceptionAgent
from minicar_twin.drive.run_e4 import DEFAULT_WEIGHTS, make_yolo_detector
from minicar_twin.il.expert import PrivilegedExpert
from minicar_twin.il.policy import (
    actions_to_targets,
    build_il_vec,
    build_vis_lidar_policy_net,
    preprocess_rgb_for_policy,
    targets_to_cmd,
)
from minicar_twin.paths import DATA_DIR, LAYOUTS_DIR, REPO_ROOT
from minicar_twin.rl.gym_env import build_ue_scenario_json
from minicar_twin.track import load_layout
from minicar_twin.ue_runner import launch_ue_lockstep
from twin_common.lockstep import TwinLockstepClient, unpack_scan_ranges


def _augment_rgb_batch(b_rgb):
    """Apply symmetric sim-to-unseen brightness, contrast, per-channel gain, grayscale mix, and noise."""
    import torch

    bsz = b_rgb.shape[0]
    dev = b_rgb.device
    ch_gain = torch.empty((bsz, 3, 1, 1), device=dev).uniform_(0.70, 1.30)
    contrast = torch.empty((bsz, 1, 1, 1), device=dev).uniform_(0.78, 1.25)
    bias = torch.empty((bsz, 1, 1, 1), device=dev).uniform_(-0.08, 0.08)
    out = b_rgb * ch_gain * contrast + bias
    # 30% probability blend toward luminance grayscale to break grass-color memorization
    gray = (0.299 * out[:, 0:1] + 0.587 * out[:, 1:2] + 0.114 * out[:, 2:3]).expand(-1, 3, -1, -1)
    mix_mask = (torch.rand((bsz, 1, 1, 1), device=dev) < 0.30).to(out.dtype)
    mix_alpha = torch.empty((bsz, 1, 1, 1), device=dev).uniform_(0.5, 1.0)
    out = out * (1.0 - mix_mask * mix_alpha) + gray * (mix_mask * mix_alpha)
    out = out + torch.randn_like(out) * 0.02
    return out.clamp(0.0, 1.0)


def train_vis_lidar_bc(
    rgb_u8: np.ndarray,
    vec: np.ndarray,
    actions: np.ndarray,
    *,
    epochs: int = 30,
    batch_size: int = 128,
    lr: float = 1e-3,
    seed: int = 42,
    save_path: Path | None = None,
) -> tuple[Any, list[float]]:
    """Train VisLidarPolicyNet on CUDA/CPU offline and return (model_eval, epoch_losses)."""
    import torch
    import torch.nn as nn
    from torch.utils.data import DataLoader, TensorDataset

    torch.manual_seed(seed)
    np.random.seed(seed)
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

    rgb_t = torch.from_numpy(rgb_u8.transpose(0, 3, 1, 2).astype(np.float32) / 255.0)
    vec_t = torch.from_numpy(vec.astype(np.float32))
    act_t = torch.from_numpy(actions.astype(np.float32))

    ds = TensorDataset(rgb_t, vec_t, act_t)
    dl = DataLoader(ds, batch_size=batch_size, shuffle=True, drop_last=False)

    model = build_vis_lidar_policy_net().to(device)
    opt = torch.optim.AdamW(model.parameters(), lr=lr, weight_decay=1e-4)
    sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, T_max=max(1, epochs))
    loss_w = torch.tensor([1.0, 2.5], device=device)  # Upweight steering accuracy
    losses: list[float] = []

    model.train()
    for _ in range(epochs):
        total = 0.0
        n_items = 0
        for b_rgb, b_vec, b_act in dl:
            b_rgb = _augment_rgb_batch(b_rgb.to(device))
            b_vec, b_act = b_vec.to(device), b_act.to(device)
            pred = model(b_rgb, b_vec)
            loss = ((pred - b_act) ** 2 * loss_w).mean()
            opt.zero_grad()
            loss.backward()
            nn.utils.clip_grad_norm_(model.parameters(), 2.0)
            opt.step()
            total += float(loss.item()) * b_rgb.shape[0]
            n_items += int(b_rgb.shape[0])
        sched.step()
        losses.append(round(total / max(1, n_items), 6))

    model.eval()
    if save_path is not None:
        save_path.parent.mkdir(parents=True, exist_ok=True)
        torch.save(model.state_dict(), save_path)
    return model, losses


def _collect_dagger_round(
    client: TwinLockstepClient,
    model: Any,
    *,
    round_idx: int,
    episodes: int = 8,
    steps_per_ep: int = 160,
    seed: int = 1000,
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    import torch

    device = next(model.parameters()).device
    layout = load_layout(LAYOUTS_DIR / "ring.json")
    road = layout.road("main").road
    expert = PrivilegedExpert(road)
    rng = np.random.default_rng(seed + round_idx * 97)
    scen_modes = ("static", "lead_slow", "pedestrian_cross", "cut_in")
    beta = max(0.0, 0.35 * (0.5 ** (round_idx - 1)))

    rgbs: list[np.ndarray] = []
    vecs: list[np.ndarray] = []
    acts: list[np.ndarray] = []

    for ep in range(episodes):
        ep_seed = seed + round_idx * 100 + ep
        start_s = float(rng.uniform(0.0, road.length))
        # Wide off-center + yaw recovery starts teach both left (+steer) and right (-steer) corrections
        lat_off = float(rng.uniform(-0.36, 0.02))
        yaw_off = float(rng.uniform(-0.24, 0.24))
        smode = scen_modes[ep % len(scen_modes)]
        obs = client.reset_episode(
            seed=ep_seed,
            layout_id="ring",
            style_id="train_dr" if (ep % 2 == 1) else "default",
            traffic_light_state="green",
            hazard_enabled=False,
            start_s=start_s,
            lateral_offset_m=lat_off,
            yaw_offset_rad=yaw_off,
            dr_sun_pitch_deg=float(rng.uniform(-68.0, -32.0)),
            dr_sun_yaw_deg=float(rng.uniform(0.0, 360.0)),
            dr_exposure_ev=float(rng.uniform(11.8, 13.2)),
            dr_cam_pitch_deg=float(rng.uniform(18.0, 22.0)),
            scenario_json=build_ue_scenario_json(smode, ep_seed, 10.0, start_s, road.length),
        )
        prev_steer = 0.0
        for _ in range(steps_per_ep):
            rgb = np.frombuffer(obs.img_rgb, dtype=np.uint8).reshape(obs.img_height, obs.img_width, 3)
            scan = np.asarray(unpack_scan_ranges(obs), dtype=np.float32) if obs.scan_count > 0 else None
            exp_spd, exp_str, _ = expert.act(x=obs.x, y=obs.y, yaw=obs.yaw, scan_ranges=scan)

            chw = preprocess_rgb_for_policy(rgb)
            vec = build_il_vec(scan, obs.speed, prev_steer)
            rgbs.append((chw * 255.0).round().astype(np.uint8).transpose(1, 2, 0))
            vecs.append(vec)
            acts.append(actions_to_targets(exp_spd, exp_str))

            with torch.no_grad():
                pred = model(
                    torch.from_numpy(chw[None]).to(device),
                    torch.from_numpy(vec[None]).to(device),
                )[0].cpu().numpy()
            stu_spd, stu_str = targets_to_cmd(pred)

            if rng.random() < beta:
                cmd_spd, cmd_str = exp_spd, exp_str
            else:
                cmd_spd, cmd_str = stu_spd, stu_str
            if rng.random() < 0.30:
                cmd_str = float(np.clip(cmd_str + float(rng.normal(0.0, 0.06)), -0.45, 0.45))

            obs = client.step_and_observe(
                speed_mps=cmd_spd,
                steer_rad=cmd_str,
                num_steps=10,
                capture_camera=True,
                capture_scan=True,
            )
            prev_steer = obs.steer_angle
            if obs.collision or obs.off_track:
                break

    return np.stack(rgbs, axis=0), np.stack(vecs, axis=0), np.stack(acts, axis=0)


def _eval_policy_closed_loop(
    client: TwinLockstepClient,
    policy_name: str,
    policy_fn: Any,
    *,
    tracks: tuple[str, ...] = ("ring", "chicane"),
) -> list[dict[str, Any]]:
    rows: list[dict[str, Any]] = []
    modes = ("static", "lead_slow", "pedestrian_cross", "cut_in")
    for track in tracks:
        style = "holdout" if track == "chicane" else "default"
        layout = load_layout(LAYOUTS_DIR / f"{track}.json")
        road = layout.road("main").road
        # On ring, start slightly off-center/angled to test covariate-shift recovery; chicane tests unseen holdout transfer
        lat0 = -0.28 if track == "ring" else -0.20
        yaw0 = 0.08 if track == "ring" else 0.0
        for idx, smode in enumerate(modes):
            ep_seed = 800 + idx
            target_dist = 8.0
            scen_json = build_ue_scenario_json(smode, ep_seed, target_distance_m=target_dist, start_s=0.35, road_length=road.length)
            obs = client.reset_episode(
                seed=ep_seed,
                layout_id=track,
                style_id=style,
                traffic_light_state="green",
                hazard_enabled=False,
                start_s=0.35,
                lateral_offset_m=lat0,
                yaw_offset_rad=yaw0,
                scenario_json=scen_json,
            )
            if hasattr(policy_fn, "reset"):
                policy_fn.reset()
            prev_steer = 0.0
            max_lane_err = 0.0
            last_obs = obs
            for _ in range(280):
                rgb = np.frombuffer(last_obs.img_rgb, dtype=np.uint8).reshape(last_obs.img_height, last_obs.img_width, 3)
                scan = np.asarray(unpack_scan_ranges(last_obs), dtype=np.float32) if last_obs.scan_count > 0 else None
                spd, str_rad = policy_fn(rgb, scan, last_obs.speed, prev_steer)
                last_obs = client.step_and_observe(
                    speed_mps=spd,
                    steer_rad=str_rad,
                    num_steps=10,
                    capture_camera=True,
                    capture_scan=True,
                )
                prev_steer = last_obs.steer_angle
                max_lane_err = max(max_lane_err, abs(last_obs.lateral_offset_m - (-0.20)))
                metrics = json.loads(last_obs.metrics_json) if last_obs.metrics_json else {}
                if last_obs.collision or last_obs.off_track or float(metrics.get("route_completion", 0.0)) >= 0.9999:
                    break

            metrics = json.loads(last_obs.metrics_json) if last_obs.metrics_json else {}
            rows.append(
                {
                    "policy": policy_name,
                    "track": track,
                    "scenario": smode,
                    "driving_score": round(float(metrics.get("driving_score", 0.0)), 4),
                    "route_completion": round(float(metrics.get("route_completion", 0.0)), 4),
                    "collisions": int(last_obs.collision),
                    "off_track": int(last_obs.off_track),
                    "max_lane_error_m": round(float(max_lane_err), 4),
                    "max_abs_jerk": round(float(metrics.get("max_abs_jerk", 0.0)), 2),
                }
            )
    return rows


def _save_il_chart(summary_rows: dict[str, dict[str, float]], out_path: Path) -> None:
    out_path.parent.mkdir(parents=True, exist_ok=True)
    names = list(summary_rows.keys())
    scores = [summary_rows[k]["mean_driving_score"] for k in names]
    comp = [summary_rows[k]["mean_route_completion"] for k in names]
    try:
        import matplotlib

        matplotlib.use("Agg")
        import matplotlib.pyplot as plt

        x = np.arange(len(names))
        w = 0.34
        fig, ax = plt.subplots(figsize=(7.6, 4.4), dpi=140)
        b1 = ax.bar(x - w / 2, scores, w, label="Mean Driving Score", color="#2b8cbe")
        b2 = ax.bar(x + w / 2, comp, w, label="Mean Route Completion", color="#41ab5d")
        ax.set_ylabel("Score [0..1]")
        ax.set_title("Phase 2 P2-3: Unseen chicane/holdout 3-Way Closed-Loop Eval")
        ax.set_xticks(x)
        ax.set_xticklabels(names)
        ax.set_ylim(0.0, 1.12)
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

    img = Image.new("RGB", (600, 360), (255, 255, 255))
    img.save(out_path)


def main() -> None:
    import torch

    parser = argparse.ArgumentParser(description="Train Pure BC vs DAgger and run 3-way closed-loop eval.")
    parser.add_argument("--launch-ue", action="store_true")
    parser.add_argument("--address", default="127.0.0.1:50071")
    parser.add_argument("--port", type=int, default=50071)
    parser.add_argument("--dataset", type=Path, default=DATA_DIR / "il" / "expert_ring.npz")
    parser.add_argument("--bc-epochs", type=int, default=35)
    parser.add_argument("--dagger-rounds", type=int, default=3)
    parser.add_argument("--dagger-epochs", type=int, default=20)
    args = parser.parse_args()

    data = np.load(args.dataset)
    rgbs = data["rgb_u8"]
    vecs = data["vec"]
    acts = data["actions"]
    print(f"[IL 1/4] Loaded expert dataset: {rgbs.shape[0]} frames from {args.dataset}", flush=True)

    models_dir = DATA_DIR / "models"
    bc_path = models_dir / "bc_policy.pt"
    dagger_path = models_dir / "dagger_policy.pt"

    print("[IL 2/4] Training Pure BC offline on CUDA...", flush=True)
    bc_model, bc_losses = train_vis_lidar_bc(rgbs, vecs, acts, epochs=args.bc_epochs, seed=42, save_path=bc_path)
    print(f"  Pure BC final loss: {bc_losses[-1]:.6f}", flush=True)

    dagger_rounds_meta: list[dict[str, Any]] = []
    agg_rgb, agg_vec, agg_act = rgbs, vecs, acts
    cur_model = bc_model

    for r_idx in range(1, args.dagger_rounds + 1):
        print(f"[IL 3/4] DAgger Round {r_idx}/{args.dagger_rounds}: collecting student rollouts in UE5...", flush=True)
        if torch.cuda.is_available():
            torch.cuda.empty_cache()
        ctx = launch_ue_lockstep(port=args.port, log_name=f"MiniCarILDaggerR{r_idx}.log") if args.launch_ue else nullcontext(args.address)
        with ctx as addr:
            client = TwinLockstepClient(address=addr, timeout=20.0)
            client.wait_until_ready(timeout=60.0)
            n_rgb, n_vec, n_act = _collect_dagger_round(client, cur_model, round_idx=r_idx, episodes=8, steps_per_ep=160)

        agg_rgb = np.concatenate([agg_rgb, n_rgb], axis=0)
        agg_vec = np.concatenate([agg_vec, n_vec], axis=0)
        agg_act = np.concatenate([agg_act, n_act], axis=0)
        cur_model, r_losses = train_vis_lidar_bc(
            agg_rgb, agg_vec, agg_act, epochs=args.dagger_epochs, seed=42 + r_idx, save_path=dagger_path
        )
        dagger_rounds_meta.append({"round": r_idx, "new_samples": int(n_rgb.shape[0]), "total_samples": int(agg_rgb.shape[0]), "final_loss": r_losses[-1]})
        print(f"  DAgger Round {r_idx}: +{n_rgb.shape[0]} samples -> total {agg_rgb.shape[0]}, loss={r_losses[-1]:.6f}", flush=True)

    print("[IL 4/4] Running 3-way closed-loop evaluation (Modular vs Pure BC vs DAgger) on unseen chicane/holdout...", flush=True)
    e6_pt = DATA_DIR / "runs" / "yolo_dr_e6" / "weights" / "best.pt"
    weights = e6_pt if e6_pt.exists() else DEFAULT_WEIGHTS
    det = make_yolo_detector(weights, conf_thresh=0.35, device="cpu")
    mod_agent = MiniCarPerceptionAgent(detector=det)

    device = next(cur_model.parameters()).device
    bc_eval_model = build_vis_lidar_policy_net().to(device)
    bc_eval_model.load_state_dict(torch.load(bc_path, map_location=device, weights_only=True))
    bc_eval_model.eval()

    def _torch_fn(m):
        def _run(rgb: np.ndarray, scan: np.ndarray | None, speed: float, prev_steer: float) -> tuple[float, float]:
            chw = preprocess_rgb_for_policy(rgb)
            v = build_il_vec(scan, speed, prev_steer)
            with torch.no_grad():
                out = m(torch.from_numpy(chw[None]).to(device), torch.from_numpy(v[None]).to(device))[0].cpu().numpy()
            return targets_to_cmd(out)

        return _run

    def _mod_fn(rgb: np.ndarray, scan: np.ndarray | None, _speed: float, _prev_steer: float) -> tuple[float, float]:
        d = mod_agent.step(rgb, dt=0.05, scan_ranges=scan)
        return d.speed_mps, d.steer_rad

    _mod_fn.reset = mod_agent.reset  # type: ignore[attr-defined]

    if torch.cuda.is_available():
        torch.cuda.empty_cache()
    eval_rows: list[dict[str, Any]] = []
    ctx = launch_ue_lockstep(port=args.port, log_name="MiniCarILEval.log") if args.launch_ue else nullcontext(args.address)
    with ctx as addr:
        client = TwinLockstepClient(address=addr, timeout=20.0)
        client.wait_until_ready(timeout=60.0)
        eval_rows.extend(_eval_policy_closed_loop(client, "Modular", _mod_fn, tracks=("ring", "chicane")))
        eval_rows.extend(_eval_policy_closed_loop(client, "Pure BC", _torch_fn(bc_eval_model), tracks=("ring", "chicane")))
        eval_rows.extend(_eval_policy_closed_loop(client, "DAgger (3R)", _torch_fn(cur_model), tracks=("ring", "chicane")))

    def _agg(track_name: str) -> dict[str, dict[str, float]]:
        out: dict[str, dict[str, float]] = {}
        for pol in ("Modular", "Pure BC", "DAgger (3R)"):
            prows = [r for r in eval_rows if r["policy"] == pol and r["track"] == track_name]
            out[pol] = {
                "mean_driving_score": round(float(np.mean([r["driving_score"] for r in prows])), 4),
                "mean_route_completion": round(float(np.mean([r["route_completion"] for r in prows])), 4),
                "collisions": int(sum(r["collisions"] for r in prows)),
                "off_track": int(sum(r["off_track"] for r in prows)),
                "mean_max_lane_err_m": round(float(np.mean([r["max_lane_error_m"] for r in prows])), 4),
            }
        return out

    ring_summary = _agg("ring")
    chicane_summary = _agg("chicane")

    out_dir = REPO_ROOT / "results" / "il"
    out_dir.mkdir(parents=True, exist_ok=True)
    payload = {
        "bc_initial_samples": int(rgbs.shape[0]),
        "bc_final_loss": bc_losses[-1],
        "dagger_rounds": dagger_rounds_meta,
        "summary_ring_perturbed": ring_summary,
        "summary_chicane_holdout": chicane_summary,
        "scenarios": eval_rows,
    }
    (out_dir / "il_benchmark.json").write_text(json.dumps(payload, indent=2), encoding="utf-8")
    _save_il_chart(chicane_summary, REPO_ROOT / "docs" / "images" / "il_bc_vs_dagger.png")

    md = [
        "# Phase 2 P2-3: 3-Way Closed-Loop Evaluation (`Modular` vs `Pure BC` vs `DAgger`)",
        "",
        "## In-Domain Perturbed (`ring/default`, `lat0=-0.28, yaw0=+0.08 rad`)",
        "",
        "| Policy | Mean Driving Score | Mean Route Completion | Collisions | Off-Track | Mean Max Lane Err (m) |",
        "|---|---:|---:|---:|---:|---:|",
    ]
    for pol, st in ring_summary.items():
        md.append(
            f"| `{pol}` | {st['mean_driving_score']:.4f} | {st['mean_route_completion']:.4f} | {st['collisions']} | {st['off_track']} | {st['mean_max_lane_err_m']:.4f} |"
        )
    md.extend(
        [
            "",
            "## Unseen Holdout (`chicane/holdout`)",
            "",
            "| Policy | Mean Driving Score | Mean Route Completion | Collisions | Off-Track | Mean Max Lane Err (m) |",
            "|---|---:|---:|---:|---:|---:|",
        ]
    )
    for pol, st in chicane_summary.items():
        md.append(
            f"| `{pol}` | {st['mean_driving_score']:.4f} | {st['mean_route_completion']:.4f} | {st['collisions']} | {st['off_track']} | {st['mean_max_lane_err_m']:.4f} |"
        )
    (out_dir / "summary.md").write_text("\n".join(md) + "\n", encoding="utf-8")
    print(json.dumps({"ring_perturbed": ring_summary, "chicane_holdout": chicane_summary}, indent=2), flush=True)


if __name__ == "__main__":
    main()
