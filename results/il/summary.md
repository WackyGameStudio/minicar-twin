# Phase 2 P2-3: 3-Way Closed-Loop Evaluation (`Modular` vs `Pure BC` vs `DAgger`)

## In-Domain Perturbed (`ring/default`, `lat0=-0.28, yaw0=+0.08 rad`)

| Policy | Mean Driving Score | Mean Route Completion | Collisions | Off-Track | Mean Max Lane Err (m) |
|---|---:|---:|---:|---:|---:|
| `Modular` | 0.7959 | 0.7959 | 0 | 0 | 0.0798 |
| `Pure BC` | 0.8203 | 0.8582 | 0 | 1 | 0.4838 |
| `DAgger (3R)` | 0.8013 | 0.8013 | 0 | 0 | 0.0798 |

## Unseen Holdout (`chicane/holdout`)

| Policy | Mean Driving Score | Mean Route Completion | Collisions | Off-Track | Mean Max Lane Err (m) |
|---|---:|---:|---:|---:|---:|
| `Modular` | 0.7791 | 0.7791 | 0 | 0 | 0.0708 |
| `Pure BC` | 0.1482 | 0.2280 | 0 | 4 | 0.3409 |
| `DAgger (3R)` | 0.1437 | 0.2210 | 0 | 4 | 0.3382 |
