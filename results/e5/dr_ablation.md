# E5: Domain Randomization Ablation (`model_base` vs `model_dr` on Unseen `chicane/holdout`)

Overall mAP@0.50 on unseen `chicane/holdout`: `model_base = 0.9645` -> `model_dr = 0.9678` (**+0.0033**).

| Class | `model_base` AP50 | `model_dr` AP50 | Delta |
|---|---:|---:|---:|
| `traffic_light_red` | 0.9901 | 1.0000 | +0.0099 |
| `traffic_light_green` | 0.9010 | 0.9010 | +0.0000 |
| `sign_stop` | 0.9967 | 1.0000 | +0.0033 |
| `hazard` | 0.9703 | 0.9703 | +0.0000 |
