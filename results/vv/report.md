# Phase 1 Closed-Loop V&V Report

- **Scenarios:** 22 / 24 PASS (criterion: `collisions == 0 && off_road == 0 && driving_score >= 0.70`)
- **ASAM Artifacts Exported:** 8 files (`results/asam/*.xodr`, `*.xosc`)

## Summary by Category

| Category | Total | Pass | Mean Score | Collisions | Min Clear (m) | Min TTC (s) | Max Abs Jerk |
|---|---:|---:|---:|---:|---:|---:|---:|
| `static_rules` | 4 | 4 | 0.853 | 0 | 99.000 | 99.000 | 800.00 |
| `lead_brake` | 4 | 4 | 1.000 | 0 | 0.674 | 2.388 | 1200.00 |
| `pedestrian_cross` | 4 | 4 | 1.000 | 0 | 0.474 | 1.956 | 800.00 |
| `cut_in` | 4 | 4 | 1.000 | 0 | 0.674 | 1.916 | 1200.00 |
| `noisy_lidar` | 4 | 4 | 1.000 | 0 | 0.713 | 7.986 | 1200.00 |
| `fog_degradation` | 4 | 2 | 0.542 | 0 | 99.000 | 99.000 | 1200.00 |

## Control Latency Stress Sweep (`chicane`, `holdout`)

| Latency (ms) | Mean Driving Score | Mean Max Lane Err (m) | Collisions | Mean Max Jerk |
|---:|---:|---:|---:|---:|
| 0 | 0.920 | 0.0720 | 0 | 800.00 |
| 50 | 0.918 | 0.0619 | 0 | 830.21 |
| 100 | 0.911 | 0.0513 | 0 | 800.00 |
| 150 | 0.909 | 0.0387 | 0 | 800.00 |
