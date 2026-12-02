# E5: Controlled Domain Randomization Ablation (`yolo_base` vs `yolo_dr` on `chicane/final_holdout`)

3-seed mean (`600 vs 600` equal frames): `mAP@0.50` `0.9999` -> `0.9999` (**+0.0000**), `mAP@0.50:0.95` `0.9599` -> `0.9701` (**+0.0102**).

| Class | `yolo_base` AP50 | `yolo_dr` AP50 | Delta |
|---|---:|---:|---:|
| `traffic_light_red` | 0.9996 ± 0.0006 | 1.0000 ± 0.0000 | +0.0004 |
| `traffic_light_green` | 1.0000 ± 0.0000 | 1.0000 ± 0.0000 | +0.0000 |
| `sign_stop` | 0.9998 ± 0.0002 | 0.9997 ± 0.0003 | -0.0001 |
| `hazard` | 1.0000 ± 0.0000 | 0.9998 ± 0.0002 | -0.0002 |
