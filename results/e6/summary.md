# Phase 2 P2-1: E6 Failure-Mining Data Engine Report

- **Mining Split:** `val_holdout` (300 frames; hard frames: `144` clean, `237` degraded probe)
- **Retrained Split:** `train_dr_e6` (`train_dr` 600 + `e6_targeted` 200 = 800 frames; 0 overlap with `val_holdout`/`final_holdout`)
- **Seeds:** [42, 100, 2026], `epochs=25`

## Untouched `final_holdout` (Clean & Degraded Stress) 3-Seed Mean ± Std

| Eval Split | Model | mAP@0.50 | mAP@0.50:0.95 | Precision | Recall |
|---|---|---:|---:|---:|---:|
| Clean `final_holdout` | `yolo_dr` (600) | 0.9999 ± 0.0001 | 0.9701 ± 0.0045 | 0.9947 | 0.9965 |
| Clean `final_holdout` | `yolo_dr_e6` (800) | 1.0000 ± 0.0000 | 0.9754 ± 0.0027 | 0.9912 | 0.9994 |
| Degraded `final_holdout` | `yolo_dr` (600) | 0.9999 ± 0.0000 | 0.8586 ± 0.0227 | 0.9944 | 0.9926 |
| Degraded `final_holdout` | `yolo_dr_e6` (800) | 1.0000 ± 0.0000 | 0.9236 ± 0.0039 | 0.9964 | 0.9990 |
