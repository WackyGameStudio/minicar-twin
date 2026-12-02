# Phase 3 P3-1: Dynamic Bicycle & Road Friction DR Evaluation

## 1.40 m/s Emergency Braking Stopping Distance (Dynamic vs Kinematic)

| Model / Friction mu | Stopping Distance (m) | Kinematic Ref (m) |
|---|---:|---:|
| `dynamic mu=0.90` | 0.2450 | 0.2450 |
| `dynamic mu=0.65` | 0.2450 | 0.2450 |
| `dynamic mu=0.45` | 0.2450 | 0.2450 |
| `dynamic mu=0.35` | 0.2854 | 0.2450 |
| `dynamic mu=0.25` | 0.3996 | 0.2450 |

## Closed-Loop Cornering Stability Across `mu` (`chicane` @ 0.65 m/s & `ring` @ 1.35 m/s)

| Track | Model | Speed (m/s) | mu | Driving Score | Route Comp | Off-Track | Max Lane Err (m) | Max Slip (deg) |
|---|---|---:|---:|---:|---:|---:|---:|---:|
| `ring` | `kinematic` | 1.35 | 0.90 | 1.0000 | 1.0000 | 0 | 0.0359 | 0.000 |
| `chicane` | `dynamic` | 0.65 | 0.90 | 0.8678 | 0.8678 | 0 | 0.1099 | 9.983 |
| `ring` | `dynamic` | 1.35 | 0.90 | 1.0000 | 1.0000 | 0 | 0.0360 | 2.315 |
| `chicane` | `dynamic` | 0.65 | 0.65 | 0.8678 | 0.8678 | 0 | 0.1095 | 10.054 |
| `ring` | `dynamic` | 1.35 | 0.65 | 1.0000 | 1.0000 | 0 | 0.0368 | 2.468 |
| `chicane` | `dynamic` | 0.65 | 0.45 | 0.8678 | 0.8678 | 0 | 0.1095 | 10.042 |
| `ring` | `dynamic` | 1.35 | 0.45 | 1.0000 | 1.0000 | 0 | 0.0351 | 2.258 |
| `chicane` | `dynamic` | 0.65 | 0.35 | 0.8684 | 0.8684 | 0 | 0.1059 | 10.132 |
| `ring` | `dynamic` | 1.35 | 0.35 | 1.0000 | 1.0000 | 0 | 0.0352 | 2.077 |
| `chicane` | `dynamic` | 0.65 | 0.25 | 0.8685 | 0.8685 | 0 | 0.1056 | 10.125 |
| `ring` | `dynamic` | 1.35 | 0.25 | 1.0000 | 1.0000 | 0 | 0.0346 | 1.926 |
