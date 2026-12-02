"""Train YOLO11n on train_base vs train_dr and evaluate E1 / E5 on holdout_eval."""

from __future__ import annotations

import argparse
import json
from pathlib import Path

from minicar_twin.datagen.projector import CLASS_NAMES
from minicar_twin.paths import DATA_DIR, REPO_ROOT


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


def _save_ablation_chart(base_holdout: dict, dr_holdout: dict, out_path: Path) -> None:
    out_path.parent.mkdir(parents=True, exist_ok=True)
    categories = ["Overall mAP50", *CLASS_NAMES]
    base_vals = [base_holdout["mAP50"], *[base_holdout["per_class_ap50"][c] for c in CLASS_NAMES]]
    dr_vals = [dr_holdout["mAP50"], *[dr_holdout["per_class_ap50"][c] for c in CLASS_NAMES]]

    try:
        import matplotlib

        matplotlib.use("Agg")
        import matplotlib.pyplot as plt
        import numpy as np

        x = np.arange(len(categories))
        w = 0.35
        fig, ax = plt.subplots(figsize=(9, 4.8), dpi=140)
        b1 = ax.bar(x - w / 2, base_vals, w, label="model_base (no DR)", color="#6c7a89")
        b2 = ax.bar(x + w / 2, dr_vals, w, label="model_dr (with DR)", color="#2b8cbe")
        ax.set_ylabel("AP @ 0.50")
        ax.set_title("MiniCarTwin E5 Domain Randomization Ablation (Unseen chicane/holdout)")
        ax.set_xticks(x)
        ax.set_xticklabels(categories, rotation=15, ha="right")
        ax.set_ylim(0.0, 1.08)
        ax.grid(axis="y", linestyle="--", alpha=0.4)
        ax.legend()
        for bars in (b1, b2):
            for bar in bars:
                h = bar.get_height()
                ax.annotate(f"{h:.2f}", xy=(bar.get_x() + bar.get_width() / 2, h), xytext=(0, 3), textcoords="offset points", ha="center", va="bottom", fontsize=8)
        fig.tight_layout()
        fig.savefig(out_path)
        plt.close(fig)
    except Exception:
        # Lightweight Pillow fallback if matplotlib is not installed
        from PIL import Image, ImageDraw

        w_img, h_img = 900, 480
        img = Image.new("RGB", (w_img, h_img), (255, 255, 255))
        draw = ImageDraw.Draw(img)
        draw.text((24, 16), "MiniCarTwin E5 DR Ablation on Unseen Holdout (AP@0.50)", fill=(20, 20, 20))
        x0, y_bottom, chart_h = 80, 410, 320
        step = 155
        for i, cat in enumerate(categories):
            cx = x0 + i * step
            bh1 = int(base_vals[i] * chart_h)
            bh2 = int(dr_vals[i] * chart_h)
            draw.rectangle([cx, y_bottom - bh1, cx + 42, y_bottom], fill=(108, 122, 137))
            draw.rectangle([cx + 48, y_bottom - bh2, cx + 90, y_bottom], fill=(43, 140, 190))
            draw.text((cx, y_bottom - bh1 - 14), f"{base_vals[i]:.2f}", fill=(80, 80, 80))
            draw.text((cx + 48, y_bottom - bh2 - 14), f"{dr_vals[i]:.2f}", fill=(20, 90, 140))
            draw.text((cx, y_bottom + 8), cat, fill=(20, 20, 20))
        img.save(out_path)


def main() -> None:
    import torch
    from ultralytics import YOLO

    parser = argparse.ArgumentParser(description="Train YOLO base vs DR and evaluate E1 / E5.")
    parser.add_argument("--epochs", type=int, default=25)
    parser.add_argument("--model", default="yolo11n.pt")
    args = parser.parse_args()

    cuda_ok = torch.cuda.is_available()
    device_name = torch.cuda.get_device_name(0) if cuda_ok else "cpu"
    device: int | str = 0 if cuda_ok else "cpu"
    print(f"Training device: {device} ({device_name}), torch={torch.__version__}", flush=True)

    datasets_dir = DATA_DIR / "datasets"
    runs_dir = DATA_DIR / "runs"
    base_yaml = datasets_dir / "train_base" / "data.yaml"
    dr_yaml = datasets_dir / "train_dr" / "data.yaml"
    holdout_yaml = datasets_dir / "holdout_eval" / "data.yaml"

    m_base = YOLO(args.model)
    m_base.train(
        data=str(base_yaml),
        epochs=args.epochs,
        imgsz=480,
        batch=16,
        seed=42,
        deterministic=True,
        device=device,
        project=str(runs_dir),
        name="yolo_base",
        exist_ok=True,
        workers=2,
        verbose=False,
    )
    best_base = YOLO(str(runs_dir / "yolo_base" / "weights" / "best.pt"))

    m_dr = YOLO(args.model)
    m_dr.train(
        data=str(dr_yaml),
        epochs=args.epochs,
        imgsz=480,
        batch=16,
        seed=42,
        deterministic=True,
        device=device,
        project=str(runs_dir),
        name="yolo_dr",
        exist_ok=True,
        workers=2,
        verbose=False,
    )
    best_dr = YOLO(str(runs_dir / "yolo_dr" / "weights" / "best.pt"))

    eval_payload = {
        "device": device_name,
        "epochs": args.epochs,
        "backbone": args.model,
        "base_in_domain_ring": _evaluate(best_base, base_yaml),
        "dr_in_domain_ring": _evaluate(best_dr, dr_yaml),
        "base_holdout_chicane": _evaluate(best_base, holdout_yaml),
        "dr_holdout_chicane": _evaluate(best_dr, holdout_yaml),
    }

    e1_dir = REPO_ROOT / "results" / "e1"
    e5_dir = REPO_ROOT / "results" / "e5"
    e1_dir.mkdir(parents=True, exist_ok=True)
    e5_dir.mkdir(parents=True, exist_ok=True)

    (e1_dir / "metrics.json").write_text(json.dumps(eval_payload, indent=2), encoding="utf-8")
    (e5_dir / "metrics.json").write_text(json.dumps(eval_payload, indent=2), encoding="utf-8")

    b_ho = eval_payload["base_holdout_chicane"]
    d_ho = eval_payload["dr_holdout_chicane"]
    b_in = eval_payload["base_in_domain_ring"]

    e1_md = [
        "# E1: Synthetic Perception Benchmark (YOLO11n on UE5 Captures)",
        "",
        f"- Device: `{device_name}` | Epochs: `{args.epochs}` | Input: `480 px` (from `640x480` UE5 capture)",
        "",
        "| Model | Eval Split | mAP@0.50 | mAP@0.50:0.95 | Precision | Recall | Inference (ms/img) |",
        "|---|---|---:|---:|---:|---:|---:|",
        f"| `yolo_base` | `ring/default` (in-domain val) | {b_in['mAP50']:.4f} | {b_in['mAP50_95']:.4f} | {b_in['precision']:.4f} | {b_in['recall']:.4f} | {b_in['inference_ms']:.2f} |",
        f"| `yolo_base` | `chicane/holdout` (unseen) | {b_ho['mAP50']:.4f} | {b_ho['mAP50_95']:.4f} | {b_ho['precision']:.4f} | {b_ho['recall']:.4f} | {b_ho['inference_ms']:.2f} |",
        f"| `yolo_dr` | `chicane/holdout` (unseen) | {d_ho['mAP50']:.4f} | {d_ho['mAP50_95']:.4f} | {d_ho['precision']:.4f} | {d_ho['recall']:.4f} | {d_ho['inference_ms']:.2f} |",
    ]
    (e1_dir / "summary.md").write_text("\n".join(e1_md) + "\n", encoding="utf-8")

    delta = round(d_ho["mAP50"] - b_ho["mAP50"], 4)
    e5_md = [
        "# E5: Domain Randomization Ablation (`model_base` vs `model_dr` on Unseen `chicane/holdout`)",
        "",
        f"Overall mAP@0.50 on unseen `chicane/holdout`: `model_base = {b_ho['mAP50']:.4f}` -> `model_dr = {d_ho['mAP50']:.4f}` (**{delta:+.4f}**).",
        "",
        "| Class | `model_base` AP50 | `model_dr` AP50 | Delta |",
        "|---|---:|---:|---:|",
    ]
    for cls_name in CLASS_NAMES:
        v1 = b_ho["per_class_ap50"][cls_name]
        v2 = d_ho["per_class_ap50"][cls_name]
        e5_md.append(f"| `{cls_name}` | {v1:.4f} | {v2:.4f} | {v2 - v1:+.4f} |")
    (e5_dir / "dr_ablation.md").write_text("\n".join(e5_md) + "\n", encoding="utf-8")

    _save_ablation_chart(b_ho, d_ho, REPO_ROOT / "docs" / "images" / "e5_dr_ablation.png")
    print(json.dumps(eval_payload, indent=2))


if __name__ == "__main__":
    main()
