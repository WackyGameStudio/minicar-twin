# E1: Synthetic Perception Benchmark (YOLO11n on UE5 Captures)

- Device: `NVIDIA GeForce RTX 5060 Laptop GPU` | Epochs: `25` | Input: `480 px` (from `640x480` UE5 capture)

| Model | Eval Split | mAP@0.50 | mAP@0.50:0.95 | Precision | Recall | Inference (ms/img) |
|---|---|---:|---:|---:|---:|---:|
| `yolo_base` | `ring/default` (in-domain val) | 1.0000 | 0.9614 | 0.9753 | 1.0000 | 3.79 |
| `yolo_base` | `chicane/holdout` (unseen) | 0.9645 | 0.8737 | 0.9570 | 0.9569 | 2.06 |
| `yolo_dr` | `chicane/holdout` (unseen) | 0.9678 | 0.9109 | 0.9813 | 0.9521 | 1.20 |
