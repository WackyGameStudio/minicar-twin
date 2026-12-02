# R1 Determinism & L1 Per-Stage Latency Benchmark

## R1: Determinism (3 trials × 60 steps, 10 substeps @ 200 Hz)

| Scenario | Trials | Steps | Max Pos Err (m) | Max Yaw Err (rad) | Physics Det | Mean Frame Diff (u8) | Frame Bit-Exact |
|---|---:|---:|---:|---:|---|---:|---|
| `ring_red_to_green_cycle` | 3 | 61 | 0.000000 | 0.000000 | PASS | 0.5243 | NO (UE TSR/TAA) |
| `chicane_unseen_clear_lap` | 3 | 61 | 0.000000 | 0.000000 | PASS | 0.7961 | NO (UE TSR/TAA) |

> Note: Kinematics & Referee state are bit-exact (`0.000 m / 0.000 rad`), while `FrontCapture` (`bAlwaysPersistRenderingState = true`) carries UE5 TSR/TAA temporal history across `ResetEpisode`; disabling TemporalAA / resetting render state is scheduled for Phase 1 C++ (`MiniCarPawn.cpp`).

## L1: Per-Stage Latency Breakdown (ms)

| Stage | Mean (ms) | p50 (ms) | p95 (ms) | p99 (ms) | Max (ms) |
|---|---:|---:|---:|---:|---:|
| `step_no_cam_ms` | 3.265 | 3.179 | 3.969 | 4.929 | 6.689 |
| `step_with_cam_ms` | 16.427 | 15.895 | 18.859 | 26.599 | 28.798 |
| `lane_cv_ms` | 1.802 | 1.782 | 2.406 | 2.640 | 3.005 |
| `yolo_cpu_ms` | 57.811 | 56.613 | 76.932 | 81.014 | 90.666 |
| `yolo_cuda_ms` | 40.373 | 39.830 | 50.892 | 58.922 | 62.030 |
| `capture_overhead_ms` (derived) | 13.162 | 12.716 | 14.890 | - | - |
