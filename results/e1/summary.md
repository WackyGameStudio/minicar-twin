# E1: Controlled Multi-Seed Perception Benchmark (YOLO11n on UE5 Captures)

- Device: `NVIDIA GeForce RTX 5060 Laptop GPU` | Epochs: `25` | Seeds: `[42, 100, 2026]` | Train splits: `600 vs 600` frames

| Model | Eval Split | mAP@0.50 | mAP@0.50:0.95 | Precision | Recall | Inference (ms/img) |
|---|---|---:|---:|---:|---:|---:|
| `yolo_base` | `ring/default` (in-domain val) | 1.0000 ± 0.0000 | 0.9798 ± 0.0021 | 0.9953 ± 0.0019 | 0.9938 ± 0.0041 | 2.44 |
| `yolo_base` | `chicane/final_holdout` (unseen) | 0.9999 ± 0.0001 | 0.9599 ± 0.0020 | 0.9950 ± 0.0006 | 0.9949 ± 0.0014 | 1.76 |
| `yolo_dr` | `chicane/final_holdout` (unseen) | 0.9999 ± 0.0001 | 0.9701 ± 0.0045 | 0.9947 ± 0.0005 | 0.9965 ± 0.0029 | 1.98 |

## E1b: Data Size × DR Scaling (`chicane/final_holdout`)

| Train Frames | Base mAP@50 | Base mAP@50:95 | DR mAP@50 | DR mAP@50:95 |
|---:|---:|---:|---:|---:|
| 200 | 0.9999 | 0.9159 | 0.9999 | 0.9148 |
| 400 | 0.9998 | 0.9395 | 0.9998 | 0.9570 |
| 600 | 1.0000 | 0.9595 | 0.9998 | 0.9746 |
