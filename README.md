# MiniCar Twin

1/10-scale front-steer mini-car digital twin in **Unreal Engine 5.8** (`C++` + `TwinCore v0.4.0`) with deterministic synchronous `Lockstep` gRPC simulation, optional single-track dynamic bicycle + road-friction DR, multi-modal sensors (RGB + `SCS_SceneDepth` + `TwinScan2D` 2D LiDAR + IMU), 200 Hz dynamic traffic, E6 failure-mining data engine, Gymnasium `-nullrhi` RL (`PPO`), `BC vs DAgger` imitation learning, ONNX Runtime deployment, ASAM OpenDRIVE/OpenSCENARIO export, `.db3` Log-to-Sim replay, 24-scenario V&V, and a **ROS 2 Jazzy** bridge (`ros2/minicar_ros2`).

> **Scope notice:** Pure simulation testbed (`StepHz = 200`, kinematic + optional dynamic bicycle dynamics and `USceneCaptureComponent2D` LDR readback). Physical 1/10 RC hardware and Sim-to-Real deployment are out of scope.

## Architecture

- **`Plugins/TwinCore` (`v0.4.0`)**: Shared `TwinCommon` (ROS REP-103 ↔ UE frame transforms), `TwinVehicle` (deterministic kinematic + optional single-track dynamic bicycle model), `TwinSensors` (`FTwinCameraModel`, `TwinScan2D`), and `TwinBridge` (gRPC `SimControl`, `Relay`, and additive multi-modal `Lockstep` hub).
- **`Source/MiniCarTwin` (`C++`)**:
  - `ATrackBuilder` & `FDynamicTrafficManager`: Procedural track mat (`ring`, unseen `chicane`), emissive `traffic_light` (`red`/`green`), 200 Hz `LeadVehicle`/`Pedestrian`/`CutInVehicle` actors, and DR lighting/exposure.
  - `AMiniCarPawn`: Calibrated front RGB + `SCS_SceneDepth` (`uint16` mm) readback, `TwinScan2D` 2D LiDAR (`181` rays, seeded noise/dropout), and kinematic/dynamic bicycle movement.
  - `FMiniCarReferee`: Deterministic substep evaluator computing CARLA-style `DrivingScore`, `RouteCompletion`, `InfractionPenalty`, `MinClearanceM`, `MinTtcS`, longitudinal/lateral acceleration, jerk, steering rate, and dynamic slip telemetry (`metrics_json`).
  - `AMiniCarGameMode`: Drains `FTwinLockstepHub` inside `Tick()` (`bAutoStep = false`) so physics, traffic, and referee advance deterministically per client step.
- **`python/src/minicar_twin`**:
  - `track/`: Parametric closed-loop geometry & 4096×3072 mat baking (`ring/default`, `ring/train_dr`, `chicane/holdout`).
  - `datagen/`: Occlusion-aware 3D->2D YOLO projector (`projector.py`), `mat_label.png` camera segmentation GT (`seg_gt.py`), `plumb_bob` lens distortion & fog/noise (`sensor_effects.py`), E6 failure-mining Data Engine (`mine_failures.py`), multi-seed `YOLO11n` DR + E1b training (`train_eval.py`), and A4 checkerboard + OpenCV calibration tooling (`calibrate_camera.py`).
  - `drive/`: Pure-NumPy metric BEV + Pure Pursuit + stop-line tracker (`lane_cv.py`), perception + curvature-warped 2D LiDAR AEB/following FSM (`agent.py`), and E4 runner (`run_e4.py` supporting PyTorch & ONNX backends).
  - `il/`: Privileged Pure-Pursuit+LiDAR expert (`expert.py`), `VisLidarPolicyNet` (`policy.py`), demo collector (`collect_expert.py`), and Pure BC vs 3-round DAgger evaluator (`train_bc_dagger.py`).
  - `rl/`: Track-agnostic `MiniCarGymEnv` (`state_lidar` `-nullrhi` @ `484 steps/s` & `vision_lidar`, `gym_env.py`) and Naive vs Shaped PPO trainer (`train_ppo.py`).
  - `infer/`: Ultralytics-free `OnnxYoloDetector`, `OnnxVisLidarPolicy`, `OnnxStatePolicy`, and ONNX export/parity suite (`onnx_runtime.py`).
  - `vv/`: 24-scenario dynamic traffic & stress matrix (`scenarios.py`), pure-stdlib ASAM OpenDRIVE 1.6 `.xodr` / OpenSCENARIO 1.2 `.xosc` exporters (`asam_export.py`), latency stress runner (`run_vv.py`), and SQLite `.db3`/`.jsonl` Log-to-Sim replay (`log_replay.py`).
  - `eval/`: Rollout determinism (`R1`), per-stage latency profiler (`L1`, `bench_r1_l1.py`), and wet-road friction DR sweep (`wet_road_eval.py`).
- **`ros2/minicar_ros2`**: ROS 2 Jazzy `ament_python` bridge (`minicar_ros2_node`) translating `/cmd_vel` (`Twist`) into Lockstep commands and publishing `/odom`, `/tf`, `/camera/image_raw` (`rgb8`), `/camera/camera_info`, `/scan` (`LaserScan`), `/imu` (`Imu`), and `/clock` (`Clock`).

## Verified Results (Phase 0 – Phase 3)

- **UE5 Automation Tests (`TwinCore+MiniCarTwin`)**: **29/29 passed** (`exit code 0`, including `MiniCarTwin.Sensors.Scan2DWallsAndHazard`, `MiniCarTwin.Traffic.DynamicActorsAndRefereeVV`, and `TwinCore.TwinVehicle.Bicycle.DynamicSlipAndFriction`).
- **Python Tests**: **56 passed** (`minicar-twin/python/tests`) + **6 passed, 1 skipped (optional mqtt)** (`TwinCore/python/tests`).
- **Phase 1 Closed-Loop 24-Scenario V&V (`minicar_twin.vv.run_vv`)**: **22/24 PASS, 0 collisions across all 24 runs** (`static_rules` 4/4 `0.853`, `lead_brake` 4/4 `1.000`, `pedestrian_cross` 4/4 `1.000`, `cut_in` 4/4 `1.000`, `noisy_lidar` 4/4 `1.000`, `fog_degradation` 2/4 where `fog=0.22` passes `1.000` and heavy `fog=0.38 + noise=12.0` hits the lane-contrast limit); `0/50/100/150 ms` latency sweep degrades smoothly (`0.920 -> 0.909`, `0` collisions) with ASAM `.xodr`/`.xosc` export.
- **Phase 2 Data Engine (E6, `mine_failures.py`)**: Mined `val_holdout` (300) and synthesized 200 targeted `ring` frames (`800` merged frames, `0` holdout hash overlap). On untouched `final_holdout`, `yolo_dr_e6` improved clean `mAP@0.50:0.95` from `0.9701` to **`0.9754`** and degraded-stress `mAP@0.50:0.95` from `0.8586` to **`0.9236 ± 0.0039` (`+6.50 pp`)**.
- **Phase 2 Imitation Learning (`Modular` vs `Pure BC` vs `DAgger (3R)`)**: On perturbed `ring/default` (`lat0=-0.28, yaw0=+0.08`), `Pure BC` drifted off-track (`off_track=1`, `mean_max_lane_err = 0.4838 m`), whereas `DAgger (3R)` (`6,480` samples) restored **`0.0798 m` (`-83.5%` error, `0` off-track)** matching `Modular`; on unseen OOD `chicane/holdout`, `Modular` passed safely (`0.7791`, `0` infractions) while raw-RGB IL hit OOD curvature/texture limits (`0.144–0.148`).
- **Phase 2 Online RL (`MiniCarGymEnv` + `PPO`)**: `-nullrhi State+LiDAR` reached **`484.36 steps/s` (`24.22x` real-time)**. Zero-shot on unseen `chicane`: `ppo_naive` hacked progress by exiting into the oncoming lane (`mean_lat_err = 0.2597 m`, `max 0.486 m`), whereas `ppo_shaped` tracked the ego lane at **`2.94 cm` (`0.0294 m`)** (`1.000` on `static` & `ped_cross`, `2` tight-traffic collisions).
- **Phase 2 ONNX Deployment & E4 Regression**: Exported `yolo11n_minicar.onnx`, `dagger_policy.onnx`, `ppo_shaped.onnx` (`1e-07` max tensor abs diff, `0.0000` closed-loop score delta, `2.47x–11.67x` CPU p50 speedup). `run_e4 --launch-ue --backend onnx` (Ultralytics-free `OnnxYoloDetector`) achieved **6/6 PASS** (`max_lane_error = 0.0057–0.0739 m`).
- **E1, E5 & E1b Perception (RTX 5060 CUDA, YOLO11n, 25 epochs, 3 seeds `[42, 100, 2026]`, equal `600 vs 600` train splits, untouched `chicane/final_holdout`)**:
  - `yolo_base` (`ring/default` -> `chicane/final_holdout`): `mAP@0.50 = 0.9999 ± 0.0001`, `mAP@0.50:0.95 = 0.9599 ± 0.0020`
  - `yolo_dr` (`ring/default + train_dr` -> `chicane/final_holdout`): `mAP@0.50 = 0.9999 ± 0.0001`, **`mAP@0.50:0.95 = 0.9701 ± 0.0045` (`+1.02 pp`)**, `Recall = 0.9965 ± 0.0029`
- **Phase 3 Extensions (`P3-1` – `P3-3`)**:
  - **Dynamic Bicycle & Friction DR (`eval/wet_road_eval.py`)**: Under `1.40 m/s` emergency braking (`MaxDecel=4.0 m/s^2`), stopping distance elongates once `mu * g < 4.0` (`0.2450 m` at `mu >= 0.45` -> `0.2854 m` at `mu=0.35` -> `0.3996 m` at `mu=0.25`, `+63.1%`); cornering slip scales from `0.000 deg` (kinematic) to `1.926–2.468 deg` (`ring`) and `9.983–10.132 deg` (`chicane`, `0` off-track).
  - **Log-to-Sim Replay (`vv/log_replay.py`)**: Recorded `120` live UE5 Lockstep steps into ROS 2-compatible SQLite `results/p3/sample_episode.db3` and replayed deterministically (`max_pos_err_m = 0.0`, `max_yaw_err_rad = 0.0`, `bit_exact = true`).
  - **Camera Calibration (`datagen/calibrate_camera.py`)**: Printable A4 SVG checkerboard (`docs/checkerboard_9x6_25mm_A4.svg`) + OpenCV pinhole/`plumb_bob` calibration self-test across `12` synthetic views (`rms_reproj_err_px = 0.37251`, `fx = 319.7517` vs `gt_fx = 320.0`).
- **ROS 2 Jazzy (`minicar_ros2`)**: Verified under WSL2 Ubuntu 24.04 (`colcon build` & consecutive `colcon test --packages-select minicar_ros2`: **2 tests, 0 errors, 0 failures, 0 skipped** covering `/odom`, `/tf`, `/camera/*`, `/scan`, `/imu`, and `/clock`).

See [`docs/experiments.md`](docs/experiments.md), [`docs/adr.md`](docs/adr.md), and [`docs/roadmap_v2.md`](docs/roadmap_v2.md) for full tables, charts, architecture decisions, and the v2.0/v2.5 roadmap.

![Control Latency Stress Sweep](docs/images/vv_latency_curve.png)

| E6 Failure-Mining Data Engine | ONNX Runtime CPU Latency | Dynamic Bicycle Friction Sweep |
| :---: | :---: | :---: |
| ![E6 Data Engine](docs/images/e6_data_engine.png) | ![ONNX Latency](docs/images/onnx_latency.png) | ![Phase 3 Friction Stability](docs/images/p3_friction_stability.png) |

## Media & Visual Verification

**Demo Video (41.5 s H.264):** [docs/media/minicar_twin_demo.mp4](docs/media/minicar_twin_demo.mp4)

![Multimodal Sensors RGB Depth 2D LiDAR Lane Seg](docs/images/v2_multimodal_sensors.png)

| Training Track (`ring/default`) | Unseen Holdout (`chicane/holdout`) |
| :---: | :---: |
| ![Training Track Chase](docs/images/a_track_v0_chase.jpg) | ![Unseen Chicane Chase](docs/images/chicane_chase.jpg) |

![Domain Randomization 2x3 Comparison](docs/images/dr_comparison_grid.png)

![E5 Domain Randomization Ablation](docs/images/e5_dr_ablation.png)

![E1b Data Size vs DR Scaling](docs/images/e1b_scaling.png)

![Dynamic Traffic V&V with 2D LiDAR](docs/media/minicar_v2_dynamic_vv.gif)

| Unseen `chicane/holdout` Closed-Loop Lap (18.63 m, ONNX) | Red-to-Green Cycle & Hazard Emergency Stop (ONNX) |
| :---: | :---: |
| ![Chicane Unseen Lap](docs/media/minicar_chicane_lap.gif) | ![Red Light and Hazard Stop](docs/media/minicar_red_light_and_hazard.gif) |

## Quickstart

### 1. Track Baking & Python Tests

```bash
cd python
uv sync
uv run python -m minicar_twin.track bake --layout ring --style default
uv run python -m minicar_twin.track bake --layout ring --style train_dr
uv run python -m minicar_twin.track bake --layout chicane --style holdout
uv run pytest -q
uv run pytest -q ../Plugins/TwinCore/python/tests
```

### 2. Synthetic Datagen, YOLO Training & Closed-Loop E4 (UE5 Offscreen)

```bash
# Generates train_base (600), train_dr (600), val_holdout (300), final_holdout (300) directly from offscreen UE5
python -m minicar_twin.datagen.generate --launch-ue

# Train 3-seed YOLO11n base vs DR + E1b scaling on GPU and evaluate on unseen chicane/final_holdout
python -m minicar_twin.datagen.train_eval --epochs 25 --seeds 42 100 2026 --run-e1b

# Run 6-scenario closed-loop Lockstep batch against FMiniCarReferee
python -m minicar_twin.drive.run_e4 --launch-ue

# Run Phase 1 24-scenario V&V suite + 0/50/100/150ms latency sweep + ASAM export
python -m minicar_twin.vv.run_vv --launch-ue

# Run R1 determinism & L1 latency breakdown benchmark (with deterministic render flag)
python -m minicar_twin.eval.bench_r1_l1 --launch-ue --deterministic-render

# Phase 2: E6 failure-mining Data Engine, BC vs DAgger IL, PPO (-nullrhi), & ONNX export/parity
python -m minicar_twin.datagen.mine_failures --launch-ue
python -m minicar_twin.il.collect_expert --launch-ue
python -m minicar_twin.il.train_bc_dagger --launch-ue
python -m minicar_twin.rl.train_ppo --launch-ue
python -m minicar_twin.infer.onnx_runtime --launch-ue
python -m minicar_twin.drive.run_e4 --launch-ue --backend onnx

# Phase 3: Wet-road friction DR sweep, SQLite .db3 Log-to-Sim replay, & checkerboard calibration self-test
python -m minicar_twin.eval.wet_road_eval --launch-ue
python -m minicar_twin.vv.log_replay --launch-ue
python -m minicar_twin.datagen.calibrate_camera --self-test --generate-svg ../docs/checkerboard_9x6_25mm_A4.svg
```

### 3. UE5 CLI Options & C++ Automation Tests

- `-TrackLayout=<id|path>`, `-TrackStyle=<style id>`
- `-MiniCarVehicle=<path>`, `-MiniCarAutopilot`, `-MiniCarView=chase|front|top`, `-MiniCarNoHUD`
- `-MiniCarShots=front,chase,top`, `-MiniCarShotDir=<dir>`, `-MiniCarShotDelay=<sec>`

```powershell
& "D:\EpicGames\UE_5.8\Engine\Binaries\Win64\UnrealEditor-Cmd.exe" MiniCarTwin.uproject -ExecCmds="Automation RunTests TwinCore+MiniCarTwin;Quit" -unattended -nop4 -nosplash -nullrhi -NoTwinBridge -log
```

### 4. ROS 2 Jazzy Bridge (WSL2 / Ubuntu 24.04)

```bash
source /opt/ros/jazzy/setup.bash
colcon build --packages-select minicar_ros2 --cmake-args -DPython3_EXECUTABLE=/usr/bin/python3
colcon test --packages-select minicar_ros2
ros2 launch minicar_ros2 minicar_bridge.launch.py bridge_address:=127.0.0.1:50071
```

## Milestones

- [x] Shared track geometry, mat baking, and UE5 procedural arena (`ring`, `chicane`)
- [x] Kinematic bicycle model (`TwinVehicle`) and calibrated front sensor model (`TwinSensors`)
- [x] Synchronous `TwinBridge Lockstep` gRPC service (`TwinCore v0.3.0`) + `USceneCaptureComponent2D` RGB readback
- [x] Analytical 3D->2D YOLO datagen, GPU training, and E1/E5 domain randomization ablation
- [x] Closed-loop CV lane tracker + YOLO FSM + automated C++ referee (`E4`)
- [x] `TwinCore v0.4.0` multi-modal sensors (`SCS_SceneDepth`, `TwinScan2D` 2D LiDAR), 200 Hz dynamic traffic, ASAM `.xodr`/`.xosc` export, and 24-scenario V&V suite (`22/24 PASS`, `0` collisions)
- [x] Phase 2 Data Engine (E6), `MiniCarGymEnv` (`-nullrhi` 484 steps/s), `BC vs DAgger`, `PPO` reward ablation, and Ultralytics-free `ONNX Runtime` deployment (`6/6 E4 PASS`)
- [x] Phase 3 Extensions: Single-track dynamic bicycle + friction DR (`wet_road_eval`), SQLite `.db3` Log-to-Sim replay (`bit_exact`), & OpenCV checkerboard calibration tooling (synthetic pinhole/`plumb_bob` self-test)
- [x] `minicar_ros2` Jazzy bridge (`/odom`, `/tf`, `/camera/*`, `/scan`, `/imu`, `/clock`) & GitHub Actions CI
