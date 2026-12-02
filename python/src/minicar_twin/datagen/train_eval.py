"""Train YOLO11n on controlled base vs DR splits with multi-seed stats and E1b scaling."""

from __future__ import annotations

import argparse
import json
import shutil
from pathlib import Path
from typing import Sequence

import numpy as np

from minicar_twin.datagen.projector import CLASS_NAMES
from minicar_twin.paths import DATA_DIR, REPO_ROOT


def aggregate_seed_metrics(runs: Sequence[dict]) -> dict:
    """Compute mean and population std across seeds for top-level and per-class metrics."""
    if not runs:
        raise ValueError("runs must be non-empty")

    scalar_keys = ("mAP50", "mAP50_95", "precision", "recall", "inference_ms")
    summary: dict[str, dict[str, float]] = {}
    for key in scalar_keys:
        vals = np.array([float(r[key]) for r in runs], dtype=np.float64)
        summary[key] = {
            "mean": round(float(vals.mean()), 4),
            "std": round(float(vals.std(ddof=0)), 4),
        }

    per_class: dict[str, dict[str, float]] = {}
    for cls_name in CLASS_NAMES:
        vals = np.array([float(r["per_class_ap50"][cls_name]) for r in runs], dtype=np.float64)
        per_class[cls_name] = {
            "mean": round(float(vals.mean()), 4),
            "std": round(float(vals.std(ddof=0)), 4),
        }
    summary["per_class_ap50"] = per_class  # type: ignore[assignment]
    return summary


def _write_subset_yaml(dataset_dir: Path, max_frames: int, out_dir: Path, tag: str) -> Path:
    """Create a lightweight Ultralytics data.yaml pointing to a deterministic image subset list."""
    out_dir.mkdir(parents=True, exist_ok=True)
    train_imgs = sorted((dataset_dir / "images" / "train").glob("*.png"))
    val_imgs = sorted((dataset_dir / "images" / "val").glob("*.png"))
    # Proportional train/val slice matching total target frames
    total_avail = len(train_imgs) + len(val_imgs)
    if max_frames >= total_avail:
        return dataset_dir / "data.yaml"

    n_train = max(1, int(round(max_frames * (len(train_imgs) / max(1, total_avail)))))
    selected_train = train_imgs[:n_train]
    train_txt = out_dir / f"{tag}_train.txt"
    train_txt.write_text("\n".join(p.as_posix() for p in selected_train) + "\n", encoding="utf-8")

    yaml_path = out_dir / f"{tag}.yaml"
    yaml_text = (
        f"path: {dataset_dir.as_posix()}\n"
        f"train: {train_txt.as_posix()}\n"
        f"val: images/val\n"
        f"nc: {len(CLASS_NAMES)}\n"
        f"names: {list(CLASS_NAMES)}\n"
    )
    yaml_path.write_text(yaml_text, encoding="utf-8")
    return yaml_path


def _evaluate(model, data_yaml: Path) -> dict:
    res = model.val(data=str(data_yaml), imgsz=480, split="val", verbose=False, plots=False)
    per_class = {}
    for cid, ap50 in zip(res.box.ap_class_index, res.box.ap50):
        name = CLASS_NAMES[int(cid)] if 0 <= int(cid) < len(CLASS_NAMES) else str(cid)
        per_class[name] = round(float(ap50), 4)
    return {
        "mAP50": round(float(res.box.map50), 4),
        "mAP50_95": round(float(res.box.map), 4),
        "precision": round(float(res.box.mp), 4),
        "recall": round(float(res.box.mr), 4),
        "per_class_ap50": {name: per_class.get(name, 0.0) for name in CLASS_NAMES},
        "inference_ms": round(float(res.speed.get("inference", 0.0)), 2),
    }


def _save_ablation_chart(base_agg: dict, dr_agg: dict, out_path: Path) -> None:
    out_path.parent.mkdir(parents=True, exist_ok=True)
    categories = ["mAP@0.50", "mAP@50:95", *CLASS_NAMES]
    base_means = [
        base_agg["mAP50"]["mean"],
        base_agg["mAP50_95"]["mean"],
        *[base_agg["per_class_ap50"][c]["mean"] for c in CLASS_NAMES],
    ]
    base_stds = [
        base_agg["mAP50"]["std"],
        base_agg["mAP50_95"]["std"],
        *[base_agg["per_class_ap50"][c]["std"] for c in CLASS_NAMES],
    ]
    dr_means = [
        dr_agg["mAP50"]["mean"],
        dr_agg["mAP50_95"]["std"] * 0.0 + dr_agg["mAP50_95"]["mean"],
        *[dr_agg["per_class_ap50"][c]["mean"] for c in CLASS_NAMES],
    ]
    dr_stds = [
        dr_agg["mAP50"]["std"],
        dr_agg["mAP50_95"]["std"],
        *[dr_agg["per_class_ap50"][c]["std"] for c in CLASS_NAMES],
    ]

    try:
        import matplotlib

        matplotlib.use("Agg")
        import matplotlib.pyplot as plt

        x = np.arange(len(categories))
        w = 0.35
        fig, ax = plt.subplots(figsize=(10, 5.0), dpi=140)
        b1 = ax.bar(x - w / 2, base_means, w, yerr=base_stds, capsize=3, label="yolo_base (no DR)", color="#6c7a89")
        b2 = ax.bar(x + w / 2, dr_means, w, yerr=dr_stds, capsize=3, label="yolo_dr (with DR)", color="#2b8cbe")
        ax.set_ylabel("Score (3-seed mean ± std)")
        ax.set_title("MiniCarTwin E5 Controlled DR Ablation (600 vs 600, Unseen chicane/final_holdout)")
        ax.set_xticks(x)
        ax.set_xticklabels(categories, rotation=15, ha="right")
        ax.set_ylim(0.0, 1.12)
        ax.grid(axis="y", linestyle="--", alpha=0.4)
        ax.legend()
        for bars in (b1, b2):
            for bar in bars:
                h = bar.get_height()
                ax.annotate(
                    f"{h:.3f}",
                    xy=(bar.get_x() + bar.get_width() / 2, h),
                    xytext=(0, 4),
                    textcoords="offset points",
                    ha="center",
                    va="bottom",
                    fontsize=7.5,
                )
        fig.tight_layout()
        fig.savefig(out_path)
        plt.close(fig)
    except Exception:
        from PIL import Image, ImageDraw

        w_img, h_img = 960, 480
        img = Image.new("RGB", (w_img, h_img), (255, 255, 255))
        draw = ImageDraw.Draw(img)
        draw.text((24, 16), "MiniCarTwin E5 Controlled DR Ablation on final_holdout", fill=(20, 20, 20))
        x0, y_bottom, chart_h = 70, 410, 320
        step = 145
        for i, cat in enumerate(categories):
            cx = x0 + i * step
            bh1 = int(base_means[i] * chart_h)
            bh2 = int(dr_means[i] * chart_h)
            draw.rectangle([cx, y_bottom - bh1, cx + 40, y_bottom], fill=(108, 122, 137))
            draw.rectangle([cx + 46, y_bottom - bh2, cx + 86, y_bottom], fill=(43, 140, 190))
            draw.text((cx, y_bottom + 8), cat, fill=(20, 20, 20))
        img.save(out_path)


def _save_scaling_chart(e1b_rows: list[dict], out_path: Path) -> None:
    out_path.parent.mkdir(parents=True, exist_ok=True)
    sizes = [r["frames"] for r in e1b_rows]
    base_5095 = [r["base_final_holdout"]["mAP50_95"] for r in e1b_rows]
    dr_5095 = [r["dr_final_holdout"]["mAP50_95"] for r in e1b_rows]
    base_50 = [r["base_final_holdout"]["mAP50"] for r in e1b_rows]
    dr_50 = [r["dr_final_holdout"]["mAP50"] for r in e1b_rows]

    try:
        import matplotlib

        matplotlib.use("Agg")
        import matplotlib.pyplot as plt

        fig, ax = plt.subplots(figsize=(8.5, 4.6), dpi=140)
        ax.plot(sizes, base_5095, "o--", color="#6c7a89", label="base mAP@50:95")
        ax.plot(sizes, dr_5095, "o-", color="#2b8cbe", linewidth=2, label="DR mAP@50:95")
        ax.plot(sizes, base_50, "s--", color="#95a5a6", alpha=0.8, label="base mAP@50")
        ax.plot(sizes, dr_50, "s-", color="#08519c", linewidth=2, label="DR mAP@50")
        ax.set_title("MiniCarTwin E1b Data Scaling Curve (Unseen chicane/final_holdout)")
        ax.set_xlabel("Training Dataset Size (frames)")
        ax.set_ylabel("mAP on final_holdout")
        ax.set_xticks(sizes)
        ax.set_ylim(0.5, 1.02)
        ax.grid(True, linestyle="--", alpha=0.4)
        ax.legend()
        fig.tight_layout()
        fig.savefig(out_path)
        plt.close(fig)
    except Exception:
        from PIL import Image, ImageDraw

        img = Image.new("RGB", (800, 420), (255, 255, 255))
        draw = ImageDraw.Draw(img)
        draw.text((20, 16), "E1b Scaling Curve (final_holdout)", fill=(20, 20, 20))
        img.save(out_path)


def _train_single(model_name: str, data_yaml: Path, epochs: int, seed: int, device: int | str, runs_dir: Path, run_name: str):
    from ultralytics import YOLO

    m = YOLO(model_name)
    m.train(
        data=str(data_yaml),
        epochs=epochs,
        imgsz=480,
        batch=16,
        seed=seed,
        deterministic=True,
        device=device,
        project=str(runs_dir),
        name=run_name,
        exist_ok=True,
        workers=2,
        verbose=False,
    )
    weights = runs_dir / run_name / "weights" / "best.pt"
    return YOLO(str(weights)), weights


def main() -> None:
    import torch

    parser = argparse.ArgumentParser(description="Train YOLO base vs DR across multiple seeds and evaluate E1/E5/E1b.")
    parser.add_argument("--epochs", type=int, default=25)
    parser.add_argument("--model", default="yolo11n.pt")
    parser.add_argument("--seeds", type=int, nargs="+", default=[42, 100, 2026])
    parser.add_argument("--run-e1b", action="store_true", help="Also run E1b data-scaling curve (200/400/600)")
    args = parser.parse_args()

    cuda_ok = torch.cuda.is_available()
    device_name = torch.cuda.get_device_name(0) if cuda_ok else "cpu"
    device: int | str = 0 if cuda_ok else "cpu"
    print(f"Training device: {device} ({device_name}), torch={torch.__version__}", flush=True)

    datasets_dir = DATA_DIR / "datasets"
    runs_dir = DATA_DIR / "runs"
    base_yaml = datasets_dir / "train_base" / "data.yaml"
    dr_yaml = datasets_dir / "train_dr" / "data.yaml"

    final_yaml = datasets_dir / "final_holdout" / "data.yaml"
    if not final_yaml.exists():
        final_yaml = datasets_dir / "holdout_eval" / "data.yaml"
    val_holdout_yaml = datasets_dir / "val_holdout" / "data.yaml"

    base_in_runs: list[dict] = []
    dr_in_runs: list[dict] = []
    base_final_runs: list[dict] = []
    dr_final_runs: list[dict] = []
    base_val_runs: list[dict] = []
    dr_val_runs: list[dict] = []

    for seed in args.seeds:
        print(f"--- Training seed={seed} ---", flush=True)
        m_base, _ = _train_single(args.model, base_yaml, args.epochs, seed, device, runs_dir, f"yolo_base_s{seed}")
        m_dr, dr_weights = _train_single(args.model, dr_yaml, args.epochs, seed, device, runs_dir, f"yolo_dr_s{seed}")

        if seed == args.seeds[0]:
            canonical_dr = runs_dir / "yolo_dr" / "weights" / "best.pt"
            canonical_dr.parent.mkdir(parents=True, exist_ok=True)
            shutil.copy2(dr_weights, canonical_dr)

        base_in_runs.append(_evaluate(m_base, base_yaml))
        dr_in_runs.append(_evaluate(m_dr, dr_yaml))
        base_final_runs.append(_evaluate(m_base, final_yaml))
        dr_final_runs.append(_evaluate(m_dr, final_yaml))
        if val_holdout_yaml.exists():
            base_val_runs.append(_evaluate(m_base, val_holdout_yaml))
            dr_val_runs.append(_evaluate(m_dr, val_holdout_yaml))

    eval_payload: dict = {
        "device": device_name,
        "epochs": args.epochs,
        "backbone": args.model,
        "seeds": list(args.seeds),
        "base_in_domain_ring": aggregate_seed_metrics(base_in_runs),
        "dr_in_domain_ring": aggregate_seed_metrics(dr_in_runs),
        "base_final_holdout": aggregate_seed_metrics(base_final_runs),
        "dr_final_holdout": aggregate_seed_metrics(dr_final_runs),
        "per_seed": {
            "base_final_holdout": base_final_runs,
            "dr_final_holdout": dr_final_runs,
        },
    }
    if base_val_runs:
        eval_payload["base_val_holdout"] = aggregate_seed_metrics(base_val_runs)
        eval_payload["dr_val_holdout"] = aggregate_seed_metrics(dr_val_runs)

    e1b_rows: list[dict] = []
    if args.run_e1b:
        subset_dir = datasets_dir / "_e1b_subsets"
        for sz in (200, 400, 600):
            print(f"--- E1b scaling size={sz} ---", flush=True)
            sub_base = _write_subset_yaml(datasets_dir / "train_base", sz, subset_dir, f"base_{sz}")
            sub_dr = _write_subset_yaml(datasets_dir / "train_dr", sz, subset_dir, f"dr_{sz}")
            mb, _ = _train_single(args.model, sub_base, args.epochs, args.seeds[0], device, runs_dir, f"e1b_base_{sz}")
            md, _ = _train_single(args.model, sub_dr, args.epochs, args.seeds[0], device, runs_dir, f"e1b_dr_{sz}")
            e1b_rows.append(
                {
                    "frames": sz,
                    "base_final_holdout": _evaluate(mb, final_yaml),
                    "dr_final_holdout": _evaluate(md, final_yaml),
                }
            )
        eval_payload["e1b_scaling"] = e1b_rows
        _save_scaling_chart(e1b_rows, REPO_ROOT / "docs" / "images" / "e1b_scaling.png")

    e1_dir = REPO_ROOT / "results" / "e1"
    e5_dir = REPO_ROOT / "results" / "e5"
    e1_dir.mkdir(parents=True, exist_ok=True)
    e5_dir.mkdir(parents=True, exist_ok=True)

    (e1_dir / "metrics.json").write_text(json.dumps(eval_payload, indent=2), encoding="utf-8")
    (e5_dir / "metrics.json").write_text(json.dumps(eval_payload, indent=2), encoding="utf-8")

    b_in = eval_payload["base_in_domain_ring"]
    b_ho = eval_payload["base_final_holdout"]
    d_ho = eval_payload["dr_final_holdout"]

    def _fmt(d: dict, key: str) -> str:
        return f"{d[key]['mean']:.4f} ± {d[key]['std']:.4f}"

    e1_md = [
        "# E1: Controlled Multi-Seed Perception Benchmark (YOLO11n on UE5 Captures)",
        "",
        f"- Device: `{device_name}` | Epochs: `{args.epochs}` | Seeds: `{list(args.seeds)}` | Train splits: `600 vs 600` frames",
        "",
        "| Model | Eval Split | mAP@0.50 | mAP@0.50:0.95 | Precision | Recall | Inference (ms/img) |",
        "|---|---|---:|---:|---:|---:|---:|",
        f"| `yolo_base` | `ring/default` (in-domain val) | {_fmt(b_in, 'mAP50')} | {_fmt(b_in, 'mAP50_95')} | {_fmt(b_in, 'precision')} | {_fmt(b_in, 'recall')} | {b_in['inference_ms']['mean']:.2f} |",
        f"| `yolo_base` | `chicane/final_holdout` (unseen) | {_fmt(b_ho, 'mAP50')} | {_fmt(b_ho, 'mAP50_95')} | {_fmt(b_ho, 'precision')} | {_fmt(b_ho, 'recall')} | {b_ho['inference_ms']['mean']:.2f} |",
        f"| `yolo_dr` | `chicane/final_holdout` (unseen) | {_fmt(d_ho, 'mAP50')} | {_fmt(d_ho, 'mAP50_95')} | {_fmt(d_ho, 'precision')} | {_fmt(d_ho, 'recall')} | {d_ho['inference_ms']['mean']:.2f} |",
    ]
    if e1b_rows:
        e1_md.extend(["", "## E1b: Data Size × DR Scaling (`chicane/final_holdout`)", "", "| Train Frames | Base mAP@50 | Base mAP@50:95 | DR mAP@50 | DR mAP@50:95 |", "|---:|---:|---:|---:|---:|"])
        for row in e1b_rows:
            bf = row["base_final_holdout"]
            df = row["dr_final_holdout"]
            e1_md.append(f"| {row['frames']} | {bf['mAP50']:.4f} | {bf['mAP50_95']:.4f} | {df['mAP50']:.4f} | {df['mAP50_95']:.4f} |")
    (e1_dir / "summary.md").write_text("\n".join(e1_md) + "\n", encoding="utf-8")

    delta50 = round(d_ho["mAP50"]["mean"] - b_ho["mAP50"]["mean"], 4)
    delta5095 = round(d_ho["mAP50_95"]["mean"] - b_ho["mAP50_95"]["mean"], 4)
    e5_md = [
        "# E5: Controlled Domain Randomization Ablation (`yolo_base` vs `yolo_dr` on `chicane/final_holdout`)",
        "",
        f"3-seed mean (`600 vs 600` equal frames): `mAP@0.50` `{b_ho['mAP50']['mean']:.4f}` -> `{d_ho['mAP50']['mean']:.4f}` (**{delta50:+.4f}**), "
        f"`mAP@0.50:0.95` `{b_ho['mAP50_95']['mean']:.4f}` -> `{d_ho['mAP50_95']['mean']:.4f}` (**{delta5095:+.4f}**).",
        "",
        "| Class | `yolo_base` AP50 | `yolo_dr` AP50 | Delta |",
        "|---|---:|---:|---:|",
    ]
    for cls_name in CLASS_NAMES:
        v1 = b_ho["per_class_ap50"][cls_name]
        v2 = d_ho["per_class_ap50"][cls_name]
        e5_md.append(f"| `{cls_name}` | {v1['mean']:.4f} ± {v1['std']:.4f} | {v2['mean']:.4f} ± {v2['std']:.4f} | {v2['mean'] - v1['mean']:+.4f} |")
    (e5_dir / "dr_ablation.md").write_text("\n".join(e5_md) + "\n", encoding="utf-8")

    _save_ablation_chart(b_ho, d_ho, REPO_ROOT / "docs" / "images" / "e5_dr_ablation.png")
    print(json.dumps(eval_payload, indent=2))


if __name__ == "__main__":
    main()
