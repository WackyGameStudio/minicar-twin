"""P2-5: ONNX export, pure-NumPy/ORT runtime wrappers, parity checks, and latency benchmarks."""

from __future__ import annotations

import argparse
from contextlib import nullcontext
import json
from pathlib import Path
import time
from typing import Any

import numpy as np
from PIL import Image

from minicar_twin.datagen.projector import CLASS_NAMES
from minicar_twin.drive.agent import Detection, MiniCarPerceptionAgent
from minicar_twin.drive.run_e4 import DEFAULT_WEIGHTS, make_yolo_detector
from minicar_twin.il.policy import (
    build_il_vec,
    build_vis_lidar_policy_net,
    preprocess_rgb_for_policy,
    targets_to_cmd,
)
from minicar_twin.paths import DATA_DIR, LAYOUTS_DIR, REPO_ROOT
from minicar_twin.rl.gym_env import STATE_DIM, build_ue_scenario_json
from minicar_twin.track import load_layout
from minicar_twin.ue_runner import launch_ue_lockstep
from twin_common.lockstep import TwinLockstepClient, unpack_scan_ranges


def letterbox_rgb(rgb: np.ndarray, target_size: int = 480) -> tuple[np.ndarray, float, float, float]:
    """Pure-NumPy/Pillow letterbox resize to (1, 3, S, S) float32 in [0, 1] + (scale, pad_x, pad_y)."""
    h, w = rgb.shape[:2]
    scale = min(target_size / max(1, w), target_size / max(1, h))
    new_w = int(round(w * scale))
    new_h = int(round(h * scale))
    pad_x = 0.5 * (target_size - new_w)
    pad_y = 0.5 * (target_size - new_h)

    resized = np.asarray(Image.fromarray(rgb, mode="RGB").resize((new_w, new_h), Image.BILINEAR), dtype=np.uint8)
    canvas = np.full((target_size, target_size, 3), 114, dtype=np.uint8)
    x0 = int(round(pad_x))
    y0 = int(round(pad_y))
    canvas[y0 : y0 + new_h, x0 : x0 + new_w] = resized
    chw = np.transpose(canvas.astype(np.float32) / 255.0, (2, 0, 1))[None].copy()
    return chw, scale, float(x0), float(y0)


def nms_xywh_numpy(boxes_xywh: np.ndarray, scores: np.ndarray, cls_ids: np.ndarray, iou_thresh: float = 0.45) -> list[int]:
    """Pure-NumPy class-aware NMS returning kept indices sorted by descending confidence."""
    if boxes_xywh.shape[0] == 0:
        return []
    x1 = boxes_xywh[:, 0] - 0.5 * boxes_xywh[:, 2]
    y1 = boxes_xywh[:, 1] - 0.5 * boxes_xywh[:, 3]
    x2 = boxes_xywh[:, 0] + 0.5 * boxes_xywh[:, 2]
    y2 = boxes_xywh[:, 1] + 0.5 * boxes_xywh[:, 3]
    areas = np.maximum(0.0, x2 - x1) * np.maximum(0.0, y2 - y1)

    order = np.argsort(-scores)
    keep: list[int] = []
    while order.size > 0:
        i = int(order[0])
        keep.append(i)
        if order.size == 1:
            break
        rest = order[1:]
        same_cls = cls_ids[rest] == cls_ids[i]
        ix1 = np.maximum(x1[i], x1[rest])
        iy1 = np.maximum(y1[i], y1[rest])
        ix2 = np.minimum(x2[i], x2[rest])
        iy2 = np.minimum(y2[i], y2[rest])
        inter = np.maximum(0.0, ix2 - ix1) * np.maximum(0.0, iy2 - iy1)
        union = areas[i] + areas[rest] - inter
        iou = np.where(union > 1e-12, inter / union, 0.0)
        order = rest[~(same_cls & (iou > iou_thresh))]
    return keep


def _ort_providers(provider: str = "auto") -> list[str]:
    import onnxruntime as ort

    avail = ort.get_available_providers()
    if provider == "cuda" and "CUDAExecutionProvider" in avail:
        return ["CUDAExecutionProvider", "CPUExecutionProvider"]
    if provider == "auto" and "CUDAExecutionProvider" in avail:
        return ["CUDAExecutionProvider", "CPUExecutionProvider"]
    return ["CPUExecutionProvider"]


class OnnxYoloDetector:
    """Ultralytics-free YOLO11 ONNX Runtime detector returning agent `Detection` objects."""

    def __init__(
        self,
        onnx_path: Path,
        *,
        conf_thresh: float = 0.35,
        iou_thresh: float = 0.45,
        imgsz: int = 480,
        provider: str = "auto",
    ) -> None:
        import onnxruntime as ort

        self.session = ort.InferenceSession(str(onnx_path), providers=_ort_providers(provider))
        self.input_name = self.session.get_inputs()[0].name
        self.conf_thresh = conf_thresh
        self.iou_thresh = iou_thresh
        self.imgsz = imgsz

    def __call__(self, rgb: np.ndarray) -> list[Detection]:
        h, w = rgb.shape[:2]
        inp, scale, pad_x, pad_y = letterbox_rgb(rgb, self.imgsz)
        raw = self.session.run(None, {self.input_name: inp})[0]
        # Shape: (1, 4 + nc, N) -> (N, 4 + nc)
        preds = raw[0].T if raw.ndim == 3 else raw
        boxes = preds[:, :4]
        cls_scores = preds[:, 4:]
        cls_ids = np.argmax(cls_scores, axis=1)
        confs = cls_scores[np.arange(preds.shape[0]), cls_ids]

        mask = confs >= self.conf_thresh
        if not np.any(mask):
            return []
        boxes_f = boxes[mask]
        confs_f = confs[mask]
        cls_f = cls_ids[mask]

        keep = nms_xywh_numpy(boxes_f, confs_f, cls_f, iou_thresh=self.iou_thresh)
        out: list[Detection] = []
        inv_s = 1.0 / max(1e-6, scale)
        for idx in keep:
            cx, cy, bw, bh = boxes_f[idx]
            xc = float(np.clip(((cx - pad_x) * inv_s) / w, 0.0, 1.0))
            yc = float(np.clip(((cy - pad_y) * inv_s) / h, 0.0, 1.0))
            wn = float(np.clip((bw * inv_s) / w, 0.0, 1.0))
            hn = float(np.clip((bh * inv_s) / h, 0.0, 1.0))
            cid = int(cls_f[idx])
            name = CLASS_NAMES[cid] if 0 <= cid < len(CLASS_NAMES) else str(cid)
            out.append(Detection(class_name=name, conf=float(confs_f[idx]), xc=xc, yc=yc, w=wn, h=hn))
        return out


class OnnxVisLidarPolicy:
    """ONNX Runtime wrapper for end-to-end VisLidarPolicyNet."""

    def __init__(self, onnx_path: Path, provider: str = "auto") -> None:
        import onnxruntime as ort

        self.session = ort.InferenceSession(str(onnx_path), providers=_ort_providers(provider))

    def __call__(self, rgb: np.ndarray, scan_ranges: np.ndarray | None, speed: float, prev_steer: float) -> tuple[float, float]:
        chw = preprocess_rgb_for_policy(rgb)[None]
        vec = build_il_vec(scan_ranges, speed, prev_steer)[None]
        out = self.session.run(None, {"rgb": chw, "vec": vec})[0][0]
        return targets_to_cmd(out)


class OnnxStatePolicy:
    """ONNX Runtime wrapper for deterministic SB3 PPO State+LiDAR actor."""

    def __init__(self, onnx_path: Path, provider: str = "auto") -> None:
        import onnxruntime as ort

        self.session = ort.InferenceSession(str(onnx_path), providers=_ort_providers(provider))
        self.input_name = self.session.get_inputs()[0].name

    def act_raw(self, obs_vec: np.ndarray) -> np.ndarray:
        x = np.asarray(obs_vec, dtype=np.float32).reshape(1, -1)
        return self.session.run(None, {self.input_name: x})[0][0]


def export_yolo_to_onnx(weights_pt: Path, out_onnx: Path, *, imgsz: int = 480) -> Path:
    from ultralytics import YOLO

    out_onnx.parent.mkdir(parents=True, exist_ok=True)
    m = YOLO(str(weights_pt))
    exported = Path(m.export(format="onnx", imgsz=imgsz, opset=17, simplify=False, verbose=False))
    if exported.resolve() != out_onnx.resolve():
        out_onnx.write_bytes(exported.read_bytes())
    return out_onnx


def export_vis_lidar_policy_to_onnx(pt_path: Path, out_onnx: Path) -> Path:
    import torch
    import torch.nn as nn

    out_onnx.parent.mkdir(parents=True, exist_ok=True)
    model = build_vis_lidar_policy_net().cpu()
    model.load_state_dict(torch.load(pt_path, map_location="cpu", weights_only=True))
    model.eval()

    class _ExportableVisLidar(nn.Module):
        def __init__(self, m: nn.Module) -> None:
            super().__init__()
            self.conv = nn.Sequential(*list(m.cnn[:6]))
            self.cnn_fc = nn.Sequential(*list(m.cnn[7:]))
            self.vec_mlp = m.vec_mlp
            self.head = m.head

        def forward(self, rgb: torch.Tensor, vec: torch.Tensor) -> torch.Tensor:
            f = self.conv(rgb)  # (N, 48, 8, 10)
            h_cat = torch.cat(
                [
                    f[:, :, 0:3, :].mean(dim=2, keepdim=True),
                    f[:, :, 2:6, :].mean(dim=2, keepdim=True),
                    f[:, :, 5:8, :].mean(dim=2, keepdim=True),
                ],
                dim=2,
            )
            pooled = h_cat.reshape(f.shape[0], f.shape[1], 3, 5, 2).mean(dim=-1)
            f_img = self.cnn_fc(pooled)
            f_vec = self.vec_mlp(vec)
            return self.head(torch.cat([f_img, f_vec], dim=-1))

    wrapper = _ExportableVisLidar(model).eval()
    d_rgb = torch.randn(1, 3, 60, 80, dtype=torch.float32)
    d_vec = torch.randn(1, 38, dtype=torch.float32)
    torch.onnx.export(
        wrapper,
        (d_rgb, d_vec),
        str(out_onnx),
        input_names=["rgb", "vec"],
        output_names=["action"],
        opset_version=17,
        dynamo=False,
    )
    return out_onnx


def export_sb3_ppo_to_onnx(zip_path: Path, out_onnx: Path) -> Path:
    import torch
    import torch.nn as nn
    from stable_baselines3 import PPO

    out_onnx.parent.mkdir(parents=True, exist_ok=True)
    ppo = PPO.load(str(zip_path), device="cpu")
    policy = ppo.policy

    class _DetActor(nn.Module):
        def __init__(self, pol: Any) -> None:
            super().__init__()
            self.pol = pol

        def forward(self, obs: torch.Tensor) -> torch.Tensor:
            features = self.pol.extract_features(obs)
            latent_pi = self.pol.mlp_extractor.forward_actor(features)
            return torch.clamp(self.pol.action_net(latent_pi), -1.0, 1.0)

    actor = _DetActor(policy).cpu().eval()
    dummy = torch.randn(1, STATE_DIM, dtype=torch.float32)
    torch.onnx.export(
        actor,
        dummy,
        str(out_onnx),
        input_names=["obs"],
        output_names=["action"],
        opset_version=17,
        dynamo=False,
    )
    return out_onnx


def _summarize_ms(vals: list[float]) -> dict[str, float]:
    arr = np.asarray(vals, dtype=np.float64)
    return {
        "mean": round(float(arr.mean()), 4),
        "p50": round(float(np.percentile(arr, 50)), 4),
        "p95": round(float(np.percentile(arr, 95)), 4),
        "p99": round(float(np.percentile(arr, 99)), 4),
    }


def _save_onnx_chart(lat_summary: dict[str, dict[str, dict[str, float]]], out_path: Path) -> None:
    out_path.parent.mkdir(parents=True, exist_ok=True)
    groups = [
        ("YOLO11n\n(640x480)", lat_summary["yolo"]["torch_cpu"]["p50"], lat_summary["yolo"]["onnx_cpu"]["p50"]),
        ("Vis+LiDAR IL\n(60x80+38d)", lat_summary["vis_lidar_il"]["torch_cpu"]["p50"], lat_summary["vis_lidar_il"]["onnx_cpu"]["p50"]),
        ("PPO Actor\n(43d MLP)", lat_summary["ppo_state"]["torch_cpu"]["p50"], lat_summary["ppo_state"]["onnx_cpu"]["p50"]),
    ]
    try:
        import matplotlib

        matplotlib.use("Agg")
        import matplotlib.pyplot as plt

        x = np.arange(len(groups))
        w = 0.34
        fig, ax = plt.subplots(figsize=(8.0, 4.4), dpi=140)
        b1 = ax.bar(x - w / 2, [g[1] for g in groups], w, label="PyTorch CPU p50 (ms)", color="#7570b3")
        b2 = ax.bar(x + w / 2, [g[2] for g in groups], w, label="ONNX Runtime CPU p50 (ms)", color="#1b9e77")
        ax.set_ylabel("Inference Latency p50 (ms)")
        ax.set_title("Phase 2 P2-5: PyTorch CPU vs ONNX Runtime CPU Latency")
        ax.set_xticks(x)
        ax.set_xticklabels([g[0] for g in groups])
        ax.grid(axis="y", linestyle="--", alpha=0.4)
        ax.legend()
        for bars in (b1, b2):
            for bar in bars:
                h = bar.get_height()
                ax.annotate(f"{h:.2f}", xy=(bar.get_x() + bar.get_width() / 2, h), xytext=(0, 3), textcoords="offset points", ha="center", va="bottom", fontsize=8)
        fig.tight_layout()
        fig.savefig(out_path)
        plt.close(fig)
        return
    except ImportError:
        pass

    Image.new("RGB", (600, 360), (255, 255, 255)).save(out_path)


def main() -> None:
    import torch
    from stable_baselines3 import PPO

    parser = argparse.ArgumentParser(description="Export Phase 2 models to ONNX & benchmark parity/latency.")
    parser.add_argument("--launch-ue", action="store_true")
    parser.add_argument("--address", default="127.0.0.1:50071")
    parser.add_argument("--port", type=int, default=50071)
    args = parser.parse_args()

    models_dir = DATA_DIR / "models"
    models_dir.mkdir(parents=True, exist_ok=True)
    out_dir = REPO_ROOT / "results" / "infer"
    out_dir.mkdir(parents=True, exist_ok=True)

    e6_pt = DATA_DIR / "runs" / "yolo_dr_e6" / "weights" / "best.pt"
    yolo_pt = e6_pt if e6_pt.exists() else DEFAULT_WEIGHTS
    dagger_pt = models_dir / "dagger_policy.pt"
    ppo_zip = models_dir / "ppo_shaped.zip"

    yolo_onnx = export_yolo_to_onnx(yolo_pt, models_dir / "yolo11n_minicar.onnx")
    dagger_onnx = export_vis_lidar_policy_to_onnx(dagger_pt, models_dir / "dagger_policy.onnx")
    ppo_onnx = export_sb3_ppo_to_onnx(ppo_zip, models_dir / "ppo_shaped.onnx")

    # Numerical parity & CPU/CUDA inference latency benchmarks
    rng = np.random.default_rng(123)
    sample_rgb = rng.integers(0, 255, size=(480, 640, 3), dtype=np.uint8)
    sample_scan = np.full(181, 2.5, dtype=np.float32)

    # 1. VisLidar IL parity & latency
    il_torch = build_vis_lidar_policy_net().cpu()
    il_torch.load_state_dict(torch.load(dagger_pt, map_location="cpu", weights_only=True))
    il_torch.eval()
    il_ort = OnnxVisLidarPolicy(dagger_onnx, provider="cpu")

    il_diffs: list[float] = []
    il_torch_ms: list[float] = []
    il_ort_ms: list[float] = []
    chw = preprocess_rgb_for_policy(sample_rgb)[None]
    vec = build_il_vec(sample_scan, 0.45, 0.1)[None]
    for _ in range(15):
        il_ort(sample_rgb, sample_scan, 0.45, 0.1)
    for _ in range(200):
        t0 = time.perf_counter()
        with torch.no_grad():
            pt_out = il_torch(torch.from_numpy(chw), torch.from_numpy(vec))[0].numpy()
        il_torch_ms.append((time.perf_counter() - t0) * 1000.0)
        t0 = time.perf_counter()
        ort_out = il_ort.session.run(None, {"rgb": chw, "vec": vec})[0][0]
        il_ort_ms.append((time.perf_counter() - t0) * 1000.0)
        il_diffs.append(float(np.max(np.abs(pt_out - ort_out))))

    # 2. PPO parity & latency
    ppo_model = PPO.load(str(ppo_zip), device="cpu")
    ppo_ort = OnnxStatePolicy(ppo_onnx, provider="cpu")
    ppo_diffs: list[float] = []
    ppo_torch_ms: list[float] = []
    ppo_ort_ms: list[float] = []
    obs_vec = rng.uniform(-0.5, 0.5, size=(STATE_DIM,)).astype(np.float32)
    for _ in range(15):
        ppo_ort.act_raw(obs_vec)
    for _ in range(200):
        t0 = time.perf_counter()
        pt_act, _ = ppo_model.predict(obs_vec, deterministic=True)
        ppo_torch_ms.append((time.perf_counter() - t0) * 1000.0)
        t0 = time.perf_counter()
        ort_act = ppo_ort.act_raw(obs_vec)
        ppo_ort_ms.append((time.perf_counter() - t0) * 1000.0)
        ppo_diffs.append(float(np.max(np.abs(pt_act - ort_act))))

    # 3. YOLO CPU vs ONNX CPU latency (plus CUDA ref)
    det_cpu = make_yolo_detector(yolo_pt, device="cpu")
    det_onnx = OnnxYoloDetector(yolo_onnx, provider="cpu")
    for _ in range(5):
        det_cpu(sample_rgb)
        det_onnx(sample_rgb)
    y_torch_ms: list[float] = []
    y_ort_ms: list[float] = []
    for _ in range(60):
        t0 = time.perf_counter()
        det_cpu(sample_rgb)
        y_torch_ms.append((time.perf_counter() - t0) * 1000.0)
        t0 = time.perf_counter()
        det_onnx(sample_rgb)
        y_ort_ms.append((time.perf_counter() - t0) * 1000.0)

    # Closed-loop DrivingScore parity on chicane (Torch vs ONNX for DAgger)
    closed_loop_parity: dict[str, Any] = {}
    ctx = launch_ue_lockstep(port=args.port, log_name="MiniCarOnnxParity.log") if args.launch_ue else nullcontext(args.address)
    with ctx as addr:
        client = TwinLockstepClient(address=addr, timeout=20.0)
        client.wait_until_ready(timeout=60.0)
        road = load_layout(LAYOUTS_DIR / "ring.json").road("main").road

        def _rollout_dagger(use_onnx: bool) -> float:
            obs = client.reset_episode(
                seed=801,
                layout_id="ring",
                style_id="default",
                traffic_light_state="green",
                start_s=0.35,
                lateral_offset_m=-0.28,
                yaw_offset_rad=0.08,
                scenario_json=build_ue_scenario_json("lead_slow", 801, 8.0, 0.35, road.length),
            )
            prev_s = 0.0
            for _ in range(260):
                rgb = np.frombuffer(obs.img_rgb, dtype=np.uint8).reshape(obs.img_height, obs.img_width, 3)
                scan = np.asarray(unpack_scan_ranges(obs), dtype=np.float32) if obs.scan_count > 0 else None
                if use_onnx:
                    spd, str_rad = il_ort(rgb, scan, obs.speed, prev_s)
                else:
                    c = preprocess_rgb_for_policy(rgb)[None]
                    v = build_il_vec(scan, obs.speed, prev_s)[None]
                    with torch.no_grad():
                        out = il_torch(torch.from_numpy(c), torch.from_numpy(v))[0].numpy()
                    spd, str_rad = targets_to_cmd(out)
                obs = client.step_and_observe(spd, str_rad, num_steps=10, capture_camera=True, capture_scan=True)
                prev_s = obs.steer_angle
                m = json.loads(obs.metrics_json) if obs.metrics_json else {}
                if obs.collision or obs.off_track or float(m.get("route_completion", 0.0)) >= 0.9999:
                    return float(m.get("driving_score", 0.0))
            m = json.loads(obs.metrics_json) if obs.metrics_json else {}
            return float(m.get("driving_score", 0.0))

        pt_score = _rollout_dagger(False)
        ort_score = _rollout_dagger(True)
        closed_loop_parity = {
            "scenario": "ring/default_lead_slow",
            "torch_driving_score": round(pt_score, 4),
            "onnx_driving_score": round(ort_score, 4),
            "abs_score_delta": round(abs(pt_score - ort_score), 4),
        }

    lat_summary = {
        "yolo": {"torch_cpu": _summarize_ms(y_torch_ms), "onnx_cpu": _summarize_ms(y_ort_ms)},
        "vis_lidar_il": {"torch_cpu": _summarize_ms(il_torch_ms), "onnx_cpu": _summarize_ms(il_ort_ms)},
        "ppo_state": {"torch_cpu": _summarize_ms(ppo_torch_ms), "onnx_cpu": _summarize_ms(ppo_ort_ms)},
    }
    payload = {
        "onnx_files": [str(yolo_onnx.relative_to(REPO_ROOT)), str(dagger_onnx.relative_to(REPO_ROOT)), str(ppo_onnx.relative_to(REPO_ROOT))],
        "tensor_parity_max_abs_diff": {
            "vis_lidar_il": round(float(max(il_diffs)), 7),
            "ppo_state": round(float(max(ppo_diffs)), 7),
        },
        "closed_loop_parity": closed_loop_parity,
        "latency_ms": lat_summary,
    }
    (out_dir / "onnx_bench.json").write_text(json.dumps(payload, indent=2), encoding="utf-8")
    _save_onnx_chart(lat_summary, REPO_ROOT / "docs" / "images" / "onnx_latency.png")

    md = [
        "# Phase 2 P2-5: ONNX Export, Parity & Latency Benchmark",
        "",
        f"- **DAgger IL Tensor Max Abs Diff:** `{payload['tensor_parity_max_abs_diff']['vis_lidar_il']:.2e}`",
        f"- **PPO State Actor Max Abs Diff:** `{payload['tensor_parity_max_abs_diff']['ppo_state']:.2e}`",
        f"- **Closed-Loop DrivingScore Parity (`{closed_loop_parity['scenario']}`):** Torch `{closed_loop_parity['torch_driving_score']:.4f}` vs ONNX `{closed_loop_parity['onnx_driving_score']:.4f}` (`|Δ| = {closed_loop_parity['abs_score_delta']:.4f}`)",
        "",
        "| Model | PyTorch CPU p50 (ms) | ONNX CPU p50 (ms) | Speedup |",
        "|---|---:|---:|---:|",
        f"| `YOLO11n` (480x480) | {lat_summary['yolo']['torch_cpu']['p50']:.2f} | {lat_summary['yolo']['onnx_cpu']['p50']:.2f} | {lat_summary['yolo']['torch_cpu']['p50'] / max(1e-6, lat_summary['yolo']['onnx_cpu']['p50']):.2f}x |",
        f"| `DAgger Vis+LiDAR IL` | {lat_summary['vis_lidar_il']['torch_cpu']['p50']:.3f} | {lat_summary['vis_lidar_il']['onnx_cpu']['p50']:.3f} | {lat_summary['vis_lidar_il']['torch_cpu']['p50'] / max(1e-6, lat_summary['vis_lidar_il']['onnx_cpu']['p50']):.2f}x |",
        f"| `PPO-Shaped State Actor` | {lat_summary['ppo_state']['torch_cpu']['p50']:.3f} | {lat_summary['ppo_state']['onnx_cpu']['p50']:.3f} | {lat_summary['ppo_state']['torch_cpu']['p50'] / max(1e-6, lat_summary['ppo_state']['onnx_cpu']['p50']):.2f}x |",
    ]
    (out_dir / "summary.md").write_text("\n".join(md) + "\n", encoding="utf-8")
    print(json.dumps(payload, indent=2), flush=True)


if __name__ == "__main__":
    main()
