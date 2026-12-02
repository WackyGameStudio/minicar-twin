# E4: Closed-Loop Vision + YOLO Lockstep Evaluation

Overall: **6/6 scenarios passed** (model: `best.pt`).

| Scenario | Layout / Style | Goal | Passed | Time (s) | Progress (m) | Max Lane Err (m) | Infractions | Modes |
|---|---|---|---|---:|---:|---:|---|---|
| `ring_clear_lap` | `ring/default` | lap | PASS | 32.05 | 18.30 | 0.0391 | none | CRUISE, STOP_SIGN_APPROACH, STOP_SIGN_DWELL, STOP_SIGN_GO |
| `ring_red_to_green_cycle` | `ring/default` | lap | PASS | 37.05 | 18.31 | 0.0398 | none | CRUISE, RED_LIGHT_WAIT, STOP_SIGN_APPROACH, STOP_SIGN_DWELL, STOP_SIGN_GO |
| `ring_stop_sign_pause` | `ring/default` | progress | PASS | 6.20 | 3.00 | 0.0057 | none | CRUISE, STOP_SIGN_APPROACH, STOP_SIGN_DWELL, STOP_SIGN_GO |
| `ring_hazard_stop` | `ring/default` | stop_hazard | PASS | 6.05 | 0.82 | 0.0392 | none | CRUISE, HAZARD_STOP |
| `chicane_unseen_clear_lap` | `chicane/holdout` | lap | PASS | 33.85 | 18.64 | 0.0739 | none | CRUISE, STOP_SIGN_APPROACH, STOP_SIGN_DWELL, STOP_SIGN_GO |
| `chicane_unseen_hazard_stop` | `chicane/holdout` | stop_hazard | PASS | 6.05 | 1.08 | 0.0244 | none | CRUISE, HAZARD_STOP |
