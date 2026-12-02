# Experiments & Verification — MiniCar Twin (Phase 0 Baseline)

All experiments run deterministically against **Unreal Engine 5.8** (`MiniCarTwin` C++ + `TwinCore v0.3.0`) over the synchronous `twin.bridge.v1.Lockstep` gRPC interface (`0.005 s` physics substep at `StepHz = 200`), with camera pixels captured directly from `USceneCaptureComponent2D` (`640x480`, `SCS_FinalColorLDR`). See [`roadmap_v2.md`](roadmap_v2.md) for the full v2.0/v2.5 V&V, multi-sensor, Data Engine, and IL/RL roadmap.

## 1. Controlled 4-Split Synthetic Dataset (`minicar_twin.datagen.generate`)

Exact 3D->2D YOLO bounding boxes are projected analytically from `ATrackBuilder` prop bounds and `FTwinCameraModel` (`vehicles/minicar.json`, `640x480`, `fx=fy=320`, `mount_pitch=20°`). A 5-bucket class-balanced sampler produces equal-sized training splits (`600 vs 600` frames, eliminating dataset-size confounding) and two physically separated unseen holdout splits (`>= 64` instances per class, `results/datagen/manifest.json`):

| Split | Layout / Style | Frames | `traffic_light_red` | `traffic_light_green` | `sign_stop` | `hazard` | Mean Luma Range |
|---|---|---:|---:|---:|---:|---:|---|
| `train_base` | `ring` / `default` (fixed sun/EV/pitch) | 600 | 123 | 133 | 135 | 258 | 126.75 – 161.48 |
| `train_dr` | `ring` / `default` + `train_dr` (DR sun/EV/pitch/pose) | 600 | 129 | 128 | 127 | 235 | 76.71 – 189.26 |
| `val_holdout` | `chicane` / `holdout` (failure-mining & E6 split) | 300 | 65 | 65 | 65 | 115 | 73.58 – 162.02 |
| `final_holdout` | `chicane` / `holdout` (strictly untouched eval split) | 300 | 64 | 64 | 71 | 109 | 82.34 – 169.12 |

![Domain randomization 2x3 comparison across base, DR, and unseen holdout](images/dr_comparison_grid.png)

![Domain-randomized training sample on ring](images/datagen_dr_sample.png)

![Unseen holdout evaluation sample on chicane](images/datagen_holdout_sample.png)

## 2. E1, E5 & E1b: Controlled Multi-Seed Perception Benchmark & Scaling

Both conditions (`yolo11n.pt`, `25 epochs`, `imgsz=480`, `batch=16`, **3 seeds `[42, 100, 2026]`**, `600 vs 600` equal frames) were trained on an **NVIDIA GeForce RTX 5060 Laptop GPU (8 GB)** (`PyTorch 2.11.0+cu128`, `Ultralytics 8.4.225`) and evaluated on the strictly untouched `chicane/final_holdout` split (`results/e1/`, `results/e5/`):

| Model | Eval Split | mAP@0.50 | mAP@0.50:0.95 | Precision | Recall | Inference (ms/img) |
|---|---|---:|---:|---:|---:|---:|
| `yolo_base` | `ring/default` (in-domain val) | 1.0000 ± 0.0000 | 0.9798 ± 0.0021 | 0.9953 ± 0.0019 | 0.9938 ± 0.0041 | 2.44 |
| `yolo_base` | `chicane/final_holdout` (unseen) | 0.9999 ± 0.0001 | 0.9599 ± 0.0020 | 0.9950 ± 0.0006 | 0.9949 ± 0.0014 | 1.76 |
| `yolo_dr` | `chicane/final_holdout` (unseen) | **0.9999 ± 0.0001** | **0.9701 ± 0.0045** | 0.9947 ± 0.0005 | **0.9965 ± 0.0029** | 1.98 |

Per-class AP@0.50 on unseen `chicane/final_holdout` (`yolo_base` → `yolo_dr`):
- `traffic_light_red`: `0.9996 ± 0.0006` → **`1.0000 ± 0.0000`** (`+0.0004`)
- `traffic_light_green`: `1.0000 ± 0.0000` → `1.0000 ± 0.0000` (`+0.0000`)
- `sign_stop`: `0.9998 ± 0.0002` → `0.9997 ± 0.0003` (`-0.0001`)
- `hazard`: `1.0000 ± 0.0000` → `0.9998 ± 0.0002` (`-0.0002`)

### E1b: Data Size × DR Scaling (`chicane/final_holdout`, `seed=42`)

| Train Frames | Base mAP@0.50 | Base mAP@0.50:0.95 | DR mAP@0.50 | DR mAP@0.50:0.95 |
|---:|---:|---:|---:|---:|
| 200 | 0.9999 | 0.9159 | 0.9999 | 0.9148 |
| 400 | 0.9998 | 0.9395 | 0.9998 | **0.9570** (`+1.75 pp`) |
| 600 | 1.0000 | 0.9595 | 0.9998 | **0.9746** (`+1.51 pp`) |

**Finding:** With equal `600 vs 600` frame budgets and balanced holdout coverage (`>= 64` instances/class), clean pinhole `mAP@0.50` saturates near `0.9999`, while domain randomization still improves tight localization (`mAP@0.50:0.95`: `0.9599` → **`0.9701`**, `+1.02 pp` across 3 seeds, and `+1.51–1.75 pp` at `400–600` frames in E1b). This saturation directly motivates **Phase 1** (lens distortion, sensor noise, Depth-based occlusion, fog/blur, and dynamic distractors).

![E5 Controlled Domain Randomization Ablation](images/e5_dr_ablation.png)

![E1b Data Size vs DR Scaling Curve](images/e1b_scaling.png)

## 3. E4: Closed-Loop BEV Pure Pursuit + YOLO Auto-Referee Batch

Evaluated the closed-loop perception stack (`minicar_twin.drive.lane_cv` pure-NumPy metric ground-plane BEV + Pure Pursuit + crosswalk/wall gating + `yolo_dr` CUDA inference + monocular-distance/BEV-stop-line armed FSM) inside live UE5 offscreen Lockstep against C++ `FMiniCarReferee` (`results/e4/summary.md`):

| Scenario | Layout / Style | Goal | Passed | Time (s) | Progress (m) | Max Lane Err (m) | Infractions | Modes Triggered |
|---|---|---|---:|---:|---:|---:|---|---|
| `ring_clear_lap` | `ring/default` | lap | **PASS** | 32.00 | 18.28 | 0.0396 | none | `CRUISE, STOP_SIGN_APPROACH, STOP_SIGN_DWELL, STOP_SIGN_GO` |
| `ring_red_to_green_cycle` | `ring/default` | lap | **PASS** | 37.10 | 18.30 | 0.0391 | none | `CRUISE, RED_LIGHT_WAIT, STOP_SIGN_APPROACH, STOP_SIGN_DWELL, STOP_SIGN_GO` |
| `ring_stop_sign_pause` | `ring/default` | progress | **PASS** | 6.20 | 3.00 | 0.0049 | none | `CRUISE, STOP_SIGN_APPROACH, STOP_SIGN_DWELL, STOP_SIGN_GO` |
| `ring_hazard_stop` | `ring/default` | stop_hazard | **PASS** | 6.05 | 0.82 | 0.0391 | none | `CRUISE, HAZARD_STOP` |
| `chicane_unseen_clear_lap` | `chicane/holdout` | lap | **PASS** | 33.90 | 18.65 | 0.0739 | none | `CRUISE, STOP_SIGN_APPROACH, STOP_SIGN_DWELL, STOP_SIGN_GO` |
| `chicane_unseen_hazard_stop` | `chicane/holdout` | stop_hazard | **PASS** | 6.05 | 1.08 | 0.0243 | none | `CRUISE, HAZARD_STOP` |

**Result: 6/6 strict PASS** (0 infractions, 0 collisions, `max_lane_error <= 0.0739 m` across both seen `ring/default` and unseen `chicane/holdout`).

![E4 closed-loop perception overlay](images/e4_closed_loop.png)

![E4 unseen chicane holdout full lap](media/minicar_chicane_lap.gif)

![E4 red-to-green wait and unseen hazard stop](media/minicar_red_light_and_hazard.gif)

## 4. R1 Determinism & L1 Per-Stage Latency (`minicar_twin.eval.bench_r1_l1`)

Measured across 3 identical-seed trials × 60 steps (`10` physics substeps @ `200 Hz` per step) and 100 timed L1 steps (`results/perf/l1_r1.json`):

### R1: Rollout Determinism

| Scenario | Trials | Steps | Max Pos Err (m) | Max Yaw Err (rad) | Physics Det | Mean Frame Diff (`u8`) | Frame Bit-Exact |
|---|---:|---:|---:|---:|---|---:|---|
| `ring_red_to_green_cycle` | 3 | 61 | `0.000000` | `0.000000` | **PASS** | `0.5276` | NO (UE TSR/TAA) |
| `chicane_unseen_clear_lap` | 3 | 61 | `0.000000` | `0.000000` | **PASS** | `0.7980` | NO (UE TSR/TAA) |

> **Note:** Vehicle kinematics and referee states are bit-exact (`0.000 m / 0.000 rad`), while `FrontCapture` (`bAlwaysPersistRenderingState = true`) carries UE5 TSR/TAA temporal history across `ResetEpisode` (`mean_frame_abs_diff < 0.80 / 255`); disabling TemporalAA / resetting capture view state is scheduled in Phase 1 C++ (`MiniCarPawn.cpp`).

### L1: Per-Stage Latency Breakdown

| Stage | Mean (ms) | p50 (ms) | p95 (ms) | p99 (ms) | Max (ms) |
|---|---:|---:|---:|---:|---:|
| `step_no_cam_ms` (10 substeps + gRPC + Referee) | 4.123 | **3.953** | 5.638 | 6.551 | 7.111 |
| `step_with_cam_ms` (+ `640x480` RGB readback) | 21.617 | **19.457** | 33.558 | 45.905 | 67.759 |
| `capture_overhead_ms` (derived) | 17.494 | **15.504** | 27.920 | - | - |
| `lane_cv_ms` (pure-NumPy BEV + Pure Pursuit) | 3.400 | **3.210** | 5.801 | 6.671 | 8.574 |
| `yolo_cpu_ms` | 76.245 | 71.825 | 138.186 | 187.643 | 251.792 |
| `yolo_cuda_ms` (`RTX 5060`) | 42.124 | **41.873** | 63.861 | 75.396 | 76.823 |

`step_no_cam_ms` runs at **~253 steps/s (`p50 = 3.953 ms`, ~12.6x real-time)**, enabling fast `-nullrhi` State+LiDAR reinforcement learning in Phase 2 while offline Vision IL uses captured RGB frames.

## 5. Phase 1: Multi-Modal Sensors, Dynamic Traffic & 24-Scenario Closed-Loop V&V (`minicar_twin.vv.run_vv`)

Phase 1 extends `TwinCore` to `v0.4.0` (additive `bytes` + JSON fields) with 200 Hz C++ dynamic actors (`FDynamicTrafficManager`), calibrated 2D LiDAR (`TwinScan2D`), depth readback (`SCS_SceneDepth`, `uint16` mm), pure-NumPy occlusion/camera-frame segmentation GT (`seg_gt.py`, `sensor_effects.py`), ASAM OpenDRIVE 1.6 / OpenSCENARIO 1.2 export (`asam_export.py`), and a curvature-warped 2D LiDAR corridor shield (`LIDAR_FOLLOW` / `LIDAR_AEB`) in `MiniCarPerceptionAgent`.

### Closed-Loop 24-Scenario V&V Matrix (`results/vv/report.md`, Criterion: `collisions == 0 && off_road == 0 && driving_score >= 0.70`)

| Category | Total | Pass | Mean Score | Collisions | Min Clear (m) | Min TTC (s) | Max Abs Jerk | Notes |
|---|---:|---:|---:|---:|---:|---:|---:|---|
| `static_rules` | 4 | 4 | `0.853` | 0 | `99.000` | `99.000` | `800.00` | Signal cycle + stop sign + DR lighting (`ring`, `chicane`) |
| `lead_brake` | 4 | 4 | `1.000` | 0 | `0.674` | `2.388` | `1200.00` | Lead vehicle brakes suddenly (`slowdown` + `full stop`) |
| `pedestrian_cross` | 4 | 4 | `1.000` | 0 | `0.474` | `1.956` | `800.00` | Crossing pedestrian triggers AEB wait then clean resume |
| `cut_in` | 4 | 4 | `1.000` | 0 | `0.674` | `1.916` | `1200.00` | Merging vehicle cuts into ego lane (`merge 1.0-1.3 s`) |
| `noisy_lidar` | 4 | 4 | `1.000` | 0 | `0.713` | `7.986` | `1200.00` | Seeded Gaussian range noise (`0.03/0.06 m`) + dropout (`8%/15%`) |
| `fog_degradation` | 4 | 2 | `0.542` | 0 | `99.000` | `99.000` | `1200.00` | `fog=0.22` passes `2/2` (`1.000`); heavy `fog=0.38, noise=12.0` fails lane contrast |
| **Total** | **24** | **22** | - | **0** | **`0.474`** | **`1.916`** | `1200.00` | **22/24 PASS (0 collisions across all 24 runs)** |

> **Honest stress boundary:** At `fog_density = 0.38` with `camera_noise_std = 12.0` (`vv_12`, `vv_24`), exponential fog attenuates road contrast until `lane_cv` stops tracking (`route_completion = 0.02 / 0.23`), defining the perception operating envelope before Phase 2 end-to-end policies.

### Control Latency Stress Sweep (`chicane`, `holdout`, `0 -> 150 ms` FIFO delay)

| Latency (ms) | Mean Driving Score | Mean Max Lane Err (m) | Collisions | Mean Max Jerk |
|---:|---:|---:|---:|---:|
| 0 | `0.920` | `0.0720` | 0 | `800.00` |
| 50 | `0.918` | `0.0619` | 0 | `830.21` |
| 100 | `0.911` | `0.0513` | 0 | `800.00` |
| 150 | `0.909` | `0.0387` | 0 | `800.00` |

![Control Latency Stress Sweep](images/vv_latency_curve.png)

### Live UE5 Multi-Modal Depth, LiDAR & Seg GT Smoke (`results/vv/depth_smoke.json`)

| Track | Depth Bytes (`640x480 u16`) | Valid Depth Pixels | Depth Min / Median / Max (mm) | LiDAR `scan_count` (Finite) | Non-Zero `seg_gt` Pixels |
|---|---:|---:|---:|---:|---:|
| `ring/default` | `614,400` | `237,743` | `153` / `319` / `5,085` | `181` (`157`) | `179,419` |
| `chicane/holdout` | `614,400` | `237,941` | `153` / `319` / `5,550` | `181` (`147`) | `181,270` |

### Phase 1 `bench_r1_l1 --deterministic-render` & E4 Regression Check

- **Deterministic Render R1 (`SetTemporalAA(false)` / `SetAntiAliasing(false)` / `SetMotionBlur(false)`, `bAlwaysPersistRenderingState = true`):** `max_pos_err_m = 0.0`, `max_yaw_err_rad = 0.0` (`physics_deterministic = true`); `mean_frame_abs_diff = 0.5243` (`ring`) and `0.7961` (`chicane`, vs `0.5276` / `0.7980` baseline — bit-exact frames remain bounded by UE5 deferred AutoExposure/Lumen state).
- **L1 Latency (`deterministic-render` run):** `step_no_cam_ms` p50 `3.179 ms`, `step_with_cam_ms` p50 `15.895 ms`, `lane_cv_ms` p50 `1.782 ms`, `yolo_cuda_ms` p50 `39.83 ms`, `yolo_cpu_ms` p50 `56.613 ms`.
- **E4 Baseline Regression Check (`minicar_twin.drive.run_e4 --launch-ue`):** **6/6 PASS** (`ring_clear_lap`, `ring_red_to_green_cycle`, `ring_stop_sign_pause`, `ring_hazard_stop`, `chicane_unseen_clear_lap`, `chicane_unseen_hazard_stop`; `max_lane_error = 0.0057–0.0739 m`, `0` violations, `0` collisions).

## 6. Phase 2: Data Engine (E6), Gym Env, Imitation Learning (BC vs DAgger), PPO RL & ONNX Deployment

### 6.1 E6 Failure-Mining Data Engine (`minicar_twin.datagen.mine_failures`)

- **Strict two-tier holdout protocol:** Failure mining ran exclusively on `val_holdout` (300 frames, `144` hard frames clean at strict `IoU<0.80 / conf<0.75 / FN / FP`, `237` hard on degraded probe); **200** targeted frames were synthesized on `ring` (`default`/`train_dr`, `67` with synthetic fog/noise + `plumb_bob` lens distortion), merged into `train_dr_e6` (`800` frames, verified **0 SHA-256 hash overlap** with `val_holdout`/`final_holdout`), and trained for 25 epochs across 3 seeds `[42, 100, 2026]` on RTX 5060 CUDA.

| Eval Split (Untouched `seed=404`) | Model | mAP@0.50 | mAP@0.50:0.95 | Precision | Recall |
|---|---|---:|---:|---:|---:|
| Clean `final_holdout` | `yolo_dr` (600) | `0.9999 ± 0.0001` | `0.9701 ± 0.0045` | `0.9947` | `0.9965` |
| Clean `final_holdout` | `yolo_dr_e6` (800) | `1.0000 ± 0.0000` | **`0.9754 ± 0.0027`** | `0.9912` | **`0.9994`** |
| Degraded `final_holdout` (Fog 0.22 + Noise 8.0 + Lens) | `yolo_dr` (600) | `0.9999 ± 0.0000` | `0.8586 ± 0.0227` | `0.9944` | `0.9926` |
| Degraded `final_holdout` (Fog 0.22 + Noise 8.0 + Lens) | `yolo_dr_e6` (800) | `1.0000 ± 0.0000` | **`0.9236 ± 0.0039` (`+6.50 pp`)** | `0.9964` | **`0.9990`** |

![E6 Data Engine Impact](images/e6_data_engine.png)

### 6.2 Standard `MiniCarGymEnv` (`rl/gym_env.py`)

- Passes `gymnasium.utils.env_checker.check_env()` in both `obs_mode="state_lidar"` (`Box(43,)`: 36 LiDAR min-pooled sectors + track-agnostic Frenet/kinematic scalars) and `obs_mode="vision_lidar"` (`Dict({"image": (60,80,3), "vec": (43,)})`).
- Live UE5 **`-nullrhi` `state_lidar` throughput:** **`484.36 steps/s` (`24.22x` real-time @ 20 Hz)** (`300` steps in `0.619 s`).

### 6.3 3-Way Closed-Loop Policy Benchmark: `Modular` vs `Pure BC` vs `DAgger (3R)` (`il/train_bc_dagger.py`)

- Expert demonstrations (`2,640` frames, `0` collisions, `0` off-track) collected on `ring`; `DAgger` ran 3 iterative rounds (`+1,280` frames/round under off-center/yaw recovery starts -> `6,480` total frames) with symmetric color/contrast/grayscale augmentation.

| Eval Domain | Policy | Mean Driving Score | Mean Route Completion | Collisions | Off-Track | Mean Max Lane Err (m) |
|---|---|---:|---:|---:|---:|---:|
| Seen Perturbed (`ring/default`, `lat0=-0.28, yaw0=+0.08`) | `Modular` | `0.7959` | `0.7959` | 0 | 0 | **`0.0798`** |
| Seen Perturbed (`ring/default`) | `Pure BC` | `0.8203` | `0.8582` | 0 | **1** | `0.4838` |
| Seen Perturbed (`ring/default`) | **`DAgger (3R)`** | `0.8013` | `0.8013` | 0 | **0** | **`0.0798`** (`-83.5%` err vs BC) |
| Unseen OOD (`chicane/holdout`) | **`Modular`** | **`0.7791`** | **`0.7791`** | 0 | **0** | **`0.0708`** |
| Unseen OOD (`chicane/holdout`) | `Pure BC` | `0.1482` | `0.2280` | 0 | 4 | `0.3409` |
| Unseen OOD (`chicane/holdout`) | `DAgger (3R)` | `0.1437` | `0.2210` | 0 | 4 | `0.3382` |

![Modular vs Pure BC vs DAgger](images/il_bc_vs_dagger.png)

> **Finding:** Under perturbed starts on the training track (`ring`), `Pure BC` suffers covariate shift (`0.4838 m` peak deviation, `1` off-track) while `DAgger (3R)` completely recovers lane-keeping (`0.0798 m`, `0` off-track). On unseen `chicane/holdout` (tighter `R=0.8 m` S-curve + cool slate texture), raw-RGB end-to-end policies still fail OOD generalization whereas metric BEV + YOLO DR (`Modular`) completes safely with `0` collisions and `0` off-track.

### 6.4 Online PPO RL & Reward Hacking Ablation (`rl/train_ppo.py`)

- Pretrained `80,000` steps (`PythonKinematicBackend`, `mirror_prob=0.5`) and fine-tuned `20,480` steps inside live UE5 `-nullrhi` (`265.26` / `253.85` training fps), evaluated **zero-shot on unseen `chicane`** across `static`, `lead_slow`, `pedestrian_cross`, `cut_in`.

| Policy | Mean Driving Score | Mean Route Completion | Mean Lat Err (m) | Max Abs Jerk | Collisions | Off-Track | Observed Behavior |
|---|---:|---:|---:|---:|---:|---:|---|
| `ppo_naive` (sparse progress) | `1.0000` | `1.0000` | **`0.2597`** (`max 0.486 m`) | `400.00` | 0 | 0 | **Reward Hacking:** exits right lane into oncoming lane to bypass right-lane traffic |
| `ppo_shaped` (lane + comfort + safety) | `0.6367` | `0.7733` | **`0.0294`** (`1.000` on `static` & `ped_cross`) | `900.00` | 2 | 0 | Tracks ego lane center at **`2.94 cm` mean error** (`8.8x` tighter); struggles on close `lead_slow`/`cut_in` tailgating |

![PPO Reward Hacking Ablation](images/rl_reward_ablation.png)

### 6.5 ONNX Export, Parity & Closed-Loop Verification (`infer/onnx_runtime.py`)

- Exported `yolo11n_minicar.onnx`, `dagger_policy.onnx`, and `ppo_shaped.onnx` (`data/models/`) with `1.00e-07` max tensor abs diff (`vis_lidar_il` & `ppo_state`) and **`0.0000` closed-loop DrivingScore delta** (`0.5603` vs `0.5603` on `ring/default_lead_slow`).
- **`run_e4 --launch-ue --backend onnx` (Ultralytics-free `OnnxYoloDetector`):** **6/6 PASS** (`max_lane_error = 0.0057–0.0739 m`, `0` violations, `0` collisions).

| Model | PyTorch CPU p50 (ms) | ONNX Runtime CPU p50 (ms) | Speedup |
|---|---:|---:|---:|
| `YOLO11n` (480×480) | `83.53` | **`33.85`** | **`2.47x`** |
| `DAgger Vis+LiDAR IL` | `2.877` | **`0.246`** | **`11.67x`** |
| `PPO-Shaped State Actor` | `0.555` | **`0.072`** | **`7.68x`** |

![PyTorch vs ONNX Latency](images/onnx_latency.png)

## 7. ROS 2 Jazzy Bridge (`ros2/minicar_ros2`)

- **WSL2 Ubuntu 24.04 / ROS 2 Jazzy (`colcon build` & `colcon test --packages-select minicar_ros2`):** **2 tests, 0 errors, 0 failures, 0 skipped** (verified across consecutive runs) — validates Twist->bicycle conversion, `/cmd_vel`, `/odom`, `/tf`, `/camera/image_raw`, `/camera/camera_info`, `/scan` (`sensor_msgs/LaserScan`, 181 rays), `/imu` (`sensor_msgs/Imu`), and `/clock` (`rosgraph_msgs/Clock`) against mock `TwinLockstepClient`.

## 8. Phase 3 — Dynamic Bicycle, Log-to-Sim Replay & Calibration Tooling

### 8.1 P3-1: Single-Track Dynamic Bicycle & Tire-Road Friction DR (`eval/wet_road_eval.py`)

- Added optional `bUseDynamicModel` linear+tanh-saturated tire slip physics (`CorneringStiffnessFront`, `CorneringStiffnessRear`, `RoadFrictionMu`, `MassKg`, `InertiaIz`) in `FTwinBicycleModel`, toggled per-episode via `ScenarioJson` (`use_dynamic_bicycle`, `road_friction_mu`) while emitting `slip_angle_rad`, `lateral_speed_mps`, and `dynamic_yaw_rate` in `metrics_json`.
- **C++ Automation Verification:** **29/29 passed** (`TwinCore+MiniCarTwin`, including `TwinCore.TwinVehicle.Bicycle.DynamicSlipAndFriction`, `UE5_EXIT=0`).
- **1.40 m/s Emergency Braking Stopping Distance (Dynamic vs Kinematic):**

| Model / Friction mu | Stopping Distance (m) | Kinematic Ref (m) |
|---|---:|---:|
| `dynamic mu=0.90` | 0.2450 | 0.2450 |
| `dynamic mu=0.65` | 0.2450 | 0.2450 |
| `dynamic mu=0.45` | 0.2450 | 0.2450 |
| `dynamic mu=0.35` | **0.2854** | 0.2450 |
| `dynamic mu=0.25` | **0.3996** (`+63.1%`) | 0.2450 |

> **Physics note:** Vehicle `MaxDecel` is `4.0 m/s^2`, so friction saturation (`mu * 9.81 < 4.0`) activates for `mu < 0.41`, elongating braking distance from `0.2450 m` to `0.2854 m` (`mu=0.35`) and `0.3996 m` (`mu=0.25`).

- **Closed-Loop Cornering Stability Across `mu` (`chicane` @ 0.65 m/s & `ring` @ 1.35 m/s):**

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

![Phase 3 Dynamic Bicycle & Friction DR](images/p3_friction_stability.png)

### 8.2 P3-2: Log-to-Sim Deterministic Replay (`vv/log_replay.py`)

- Recorded `120` live UE5 Lockstep frames into ROS 2 `rosbag2`-compatible SQLite `results/p3/sample_episode.db3` (`topics` + `messages` tables) and replayed the recorded `(speed_mps, steer_rad)` command sequence against a fresh UE5 reset (`results/p3/log_replay_report.json`):
  - `steps_replayed`: **`120`**
  - `max_pos_err_m`: **`0.0`**
  - `max_yaw_err_rad`: **`0.0`**
  - `bit_exact`: **`true`**

### 8.3 P3-3: Camera Calibration Tooling (`datagen/calibrate_camera.py`)

- Generated printable A4 checkerboard target `docs/checkerboard_9x6_25mm_A4.svg` (`210.0mm x 297.0mm`, `9x6` inner corners, `25mm` squares).
- OpenCV pinhole + `plumb_bob` self-test (`calibrate_camera --self-test`, `results/p3/calibration_check.json`) across **12 synthetic views** (`640x480`, `gt_fx = 320.0`, `gt_k1 = -0.12`): recovered `fx = 319.7517`, `fy = 319.9407`, `cx = 320.3708`, `cy = 239.6044`, `rms_reproj_err_px = 0.37251`.
- **Scope note:** Pure simulation project (no physical Sim-to-Real hardware); this tooling verifies the OpenCV pinhole/`plumb_bob` calibration pipeline on synthetic checkerboard views alongside printable A4 SVG target generation.
