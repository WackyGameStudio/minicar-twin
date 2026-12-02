# E4: Closed-Loop Vision + YOLO Lockstep Evaluation

Overall: **2/6 scenarios passed** (model: `best.pt`).

| Scenario | Layout / Style | Goal | Passed | Time (s) | Progress (m) | Max Lane Err (m) | Infractions | Modes |
|---|---|---|---|---:|---:|---:|---|---|
| `ring_clear_lap` | `ring/default` | lap | FAIL | 15.35 | 8.52 | 0.3248 | off_track | CRUISE |
| `ring_red_to_green_cycle` | `ring/default` | lap | FAIL | 20.10 | 8.72 | 0.3285 | off_track | CRUISE, RED_LIGHT_WAIT |
| `ring_stop_sign_pause` | `ring/default` | progress | FAIL | 5.95 | 3.02 | 0.0380 | stop_sign | CRUISE, STOP_SIGN_APPROACH, STOP_SIGN_DWELL, STOP_SIGN_GO |
| `ring_hazard_stop` | `ring/default` | stop_hazard | PASS | 6.05 | 0.94 | 0.0841 | none | CRUISE, HAZARD_STOP |
| `chicane_unseen_clear_lap` | `chicane/holdout` | lap | FAIL | 34.35 | 18.63 | 0.0918 | stop_sign | CRUISE, STOP_SIGN_APPROACH, STOP_SIGN_DWELL, STOP_SIGN_GO |
| `chicane_unseen_hazard_stop` | `chicane/holdout` | stop_hazard | PASS | 6.05 | 1.22 | 0.0693 | none | CRUISE, HAZARD_STOP |
