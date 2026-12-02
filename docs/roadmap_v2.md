# MiniCar Twin v2.0 / v2.5 Roadmap

> **Goal:** Evolve `MiniCar Twin` from a *"1/10-scale mini-car YOLO demo"* into an **"Autonomous Driving Closed-Loop V&V, Multi-Sensor, Data Engine & Policy Learning (IL/RL) Testbed"** aligned with domestic and global AD simulation / verification / learning engineering roles.

---

## 1. Target Architecture (Before → After)

```mermaid
flowchart LR
    subgraph UE5["UE 5.8 + TwinCore v0.4.0 (Deterministic Lockstep 200Hz)"]
        TB["ATrackBuilder\n(Dynamic NPC/Pedestrian/TrafficLight/DR/Friction μ)"]
        VH["TwinVehicle\n(Kinematic + Dynamic Bicycle)"]
        SN["TwinSensors\n(RGB + Depth + TwinScan2D LiDAR + IMU)"]
        RF["FMiniCarReferee v2\n(Driving Score / TTC / Jerk / Infractions)"]
        HUB["FTwinLockstepHub\n(gRPC: packed bytes + scenario/metrics JSON)"]
        TB --> SN
        VH --> RF
        VH --> HUB
        SN --> HUB
        RF --> HUB
    end

    subgraph PY["Python Stack (minicar_twin)"]
        DG["1. Occlusion-Aware Datagen\n(mat_label projection + Depth occlusion + distortion/noise)"]
        DE["2. Data Engine (E6)\n(val_holdout failure mining -> targeted synthesis)"]
        GYM["3. MiniCarGymEnv\n(state_lidar -nullrhi fast / vision_lidar)"]
        POL["4. Policies & Inference (infer/)\n- Modular: BEV + YOLO(ONNX) + Pure Pursuit + FSM\n- IL: BC vs DAgger\n- RL: PPO (State+LiDAR)"]
        VV["5. Closed-Loop V&V Suite\n(24+ scenarios · latency injection · Driving Score · CI gate)"]
        ROS["6. ROS 2 Jazzy Bridge\n(/odom /tf /camera /scan /clock /cmd_vel + rosbag2)"]
    end

    HUB <-->|"Lockstep gRPC\n(no repeated fields)"| DG
    HUB <--> GYM
    HUB <--> VV
    HUB <--> ROS
    DG --> DE --> POL
    GYM --> POL --> VV
```

### Core Design Principles
1. **Protobuf Windows DLL Heap Boundary**: Keep zero `repeated` fields in `lockstep.proto` (per `Plugins/TwinCore/TwinBridge/Proto/twin/bridge/v1/lockstep.proto`). Transmit LiDAR/Depth arrays as packed little-endian `bytes` and dynamic scenario specs/extended telemetry as JSON `string` (`scenario_json`, `metrics_json`).
2. **Dual Training Path (RTX 5060 8 GB & Throughput Reality)**:
   - **Vision IL (BC / DAgger)**: Collect frames in UE5 offscreen Lockstep, terminate UE5, and train offline on GPU (8 GB VRAM dedicated to PyTorch).
   - **Online RL (PPO)**: Use `capture_camera=false` + `-nullrhi` high-speed State+LiDAR mode to avoid `SceneCapture2D` readback bottlenecks.
3. **Strict Two-Tier Holdout Separation (No Data Leakage)**:
   - `val_holdout` (`chicane/holdout`): Used strictly for failure mining (E6 Data Engine) and threshold diagnostics.
   - `final_holdout` (`chicane/holdout`, independent seed): Strictly untouched until final evaluation reporting.
4. **Reuse Existing Verified Assets**: Connect the already-implemented `TwinScan2D` 2D LiDAR raycaster (`Plugins/TwinCore/TwinSensors`) and 512 px/m `mat_label.png` ground truth (`python/src/minicar_twin/track/bake.py`) rather than rebuilding from scratch.
5. **Additive `TwinCore` Backward Compatibility**: Keep `TwinCore v0.4.0` proto/struct additions strictly additive with safe defaults so sibling projects (`amr-fleet-twin` @ `v0.2.0`) remain compatible.

---

## 2. Phase-by-Phase Execution Plan

### Phase 0. Reliability Recovery & Fair Baseline (2–3 days)
*Objective: Eliminate immediate red flags — fix E4 2/6 PASS to 6/6 PASS, remove dataset-size confounding, add multi-seed stats & E1b scaling, and report R1/L1.*

| ID | Target Files / Symbols | Planned Changes | Exit Gate (KPI) |
| :--- | :--- | :--- | :--- |
| **P0-1** | `drive/lane_cv.py`<br>`drive/agent.py` | Pure-NumPy metric BEV homography (`CameraIntrinsics` SSOT), geometric Pure Pursuit (`L=0.26 m`), temporal single-line gating, BEV stop-line detector, armed stop-sign latch + monocular distance estimation (`d = fy * H / h_px`) | E4 **6/6 PASS**; `max_lane_error < 0.12 m`; `off_track = 0`; `stop_sign_violation = 0` |
| **P0-2** | `datagen/generate.py`<br>`datagen/train_eval.py` | 5-bucket class-balanced sampling; equal `train_base` (600) vs `train_dr` (600); split `val_holdout` (300) vs `final_holdout` (300, >=60/class); 3-seed mean±std (`42, 100, 2026`); E1b scaling curve (`200/400/600`) | Zero confounding in E1/E5/E1b; `>= 60` instances/class in holdouts; multi-seed plots |
| **P0-3** | `eval/bench_r1_l1.py`<br>`docs/experiments.md` | R1 determinism check (3 runs × 60 steps: frame SHA-256 match + trajectory error); L1 per-stage latency (`no_cam` step, `with_cam` readback overhead, `lane_cv`, YOLO CPU/CUDA `p50/p95/p99`) | R1 100% hash match & `0.000 m` drift; `results/perf/l1_r1.json` generated |
| **P0-4** | `python/pyproject.toml`<br>`.github/workflows/ci.yml` | Split heavy dependencies (`ml`, `rl`, `onnx`) into `[project.optional-dependencies]` so CI stays fast and pure-NumPy/Pillow while local GPU runs stay 1-command reproducible | CI `pytest` passes cleanly without `cv2`/`torch`/`matplotlib` |

### Phase 1. Multi-Modal Sensors, Dynamic Traffic & V&V Standards (5–7 days)
*Objective: Meet core AD Simulation / V&V / Sensor Simulation job requirements (MORAI, 42dot, RideFlux, InnoSimulation, UAI Networks, Applied Intuition).*

| ID | Target Files / Symbols | Planned Changes | Exit Gate (KPI) |
| :--- | :--- | :--- | :--- |
| **P1-1** | `lockstep.proto`<br>`TwinLockstepHub.h`<br>`twin_common/lockstep.py` | Additive `TwinCore v0.4.0`: `scenario_json`, `capture_depth`, `capture_scan`, packed `bytes scan_ranges_f32`, `img_depth_u16`, `metrics_json` (zero `repeated` fields) | `TwinCore` UE Automation & pytest 100% pass; backward compatible |
| **P1-2** | `MiniCarPawn.cpp`<br>`MiniCarGameMode.cpp`<br>`vehicles/minicar.json` | Mount `TwinScan2D` 2D LiDAR on `AMiniCarPawn`; seeded Gaussian range noise, beam dropout, and IMU/odometry drift options | UE test: obstacle range `< 1 cm` at zero noise; deterministic under fixed seed |
| **P1-3** | `MiniCarPawn.cpp`<br>`datagen/projector.py`<br>`datagen/seg_gt.py` | `SCS_SceneDepth` (`uint16` mm) capture; Depth-based occlusion ratio filtering (`occlusion_ratio <= 0.75`); `mat_label.png` BEV/homography projection for lane segmentation GT; real OpenCV `plumb_bob` distortion + blur/fog DR | Zero ghost labels behind occluders; distortion overlay alignment `< 2 px` |
| **P1-4** | `TrackBuilder.h`<br>`DynamicTraffic.h`<br>`scenarios/*.yaml` | Deterministic 200Hz dynamic actors: lead vehicle (IDM + emergency brake), crosswalk pedestrian, cut-in vehicle; OpenSCENARIO-aligned YAML (`Init/Storyboard/Trigger/Action`) + lightweight `.xosc`/`.xodr` exporter; 24-scenario matrix | 24 scenarios execute headless; dynamic actor trajectories 100% deterministic |
| **P1-5** | `MiniCarReferee.h/.cpp`<br>`eval/vv_report.py` | CARLA-style `Driving Score = RC × Π(penalty)`, minimum **TTC**, minimum obstacle clearance, nuPlan-style **Jerk / $a_x$ / $a_y$ / steer rate**, control **latency injection** (`0/50/100/150 ms`) stress curve | `results/vv/report.md` + latency degradation curve |

### Phase 2. Data Engine (E6), Policy Learning (IL/RL) & Edge Inference (7–10 days)
*Objective: Close the full AD learning loop — Data Engine -> Imitation Learning -> RL -> ONNX Deployment.*

| ID | Target Files / Symbols | Planned Changes | Exit Gate (KPI) |
| :--- | :--- | :--- | :--- |
| **P2-1** | `datagen/mine_failures.py`<br>`results/e6/` | Mine `yolo_dr` FN/FP/low-conf frames on `val_holdout`; cluster failure conditions (distance, EV, pitch, occlusion); synthesize 200 targeted frames; retrain `yolo_dr_e6`; evaluate on untouched `final_holdout` & 24-scenario V&V | Quantified AP & Driving Score delta on untouched `final_holdout` |
| **P2-2** | `rl/gym_env.py` | Standard `gymnasium.Env` (`MiniCarGymEnv`) supporting `obs_mode="state_lidar"` (`-nullrhi` fast) and `"vision_lidar"`, continuous `(speed, steer)` actions | Passes `gymnasium.utils.env_checker.check_env()`; steps/s benchmarked |
| **P2-3** | `il/collect_expert.py`<br>`il/train_bc_dagger.py` | Collect ~8k frames with privileged expert (`TrackAutopilot` + GT braking + CARLA-Roach lateral/yaw noise); train lightweight RGB+LiDAR+speed policy offline; run 2–3 DAgger rounds; 3-way eval (`Modular` vs `Pure BC` vs `DAgger`) on `chicane/holdout` | Demonstrates Pure BC covariate shift failure vs DAgger Driving Score recovery |
| **P2-4** | `rl/train_ppo.py` | `stable-baselines3` PPO in `-nullrhi` `state_lidar` mode; progress - lateral error - jerk - violation reward shaping; document Reward Hacking diagnosis & fix | Unseen `chicane` generalization + reward ablation plot |
| **P2-5** | `infer/onnx_runtime.py`<br>`drive/run_e4.py` | Export YOLO11n + IL/RL policy to ONNX; benchmark `onnxruntime` (CUDA/CPU EP) vs PyTorch eager | Latency/throughput speedup & `|ΔDrivingScore| < 0.01` parity |

### Phase 3. Advanced Extensions (Optional, 3–5 days)
- **P3-1 Dynamic Bicycle & Friction DR**: Add cornering stiffness ($C_f, C_r$), slip angle, and road friction ($\mu \in [0.35, 0.9]$) to `TwinBicycleModel.cpp`; evaluate wet-road control stability.
- **P3-2 ROS 2 Full-Stack & `rosbag2` Log-to-Sim**: Add `/clock` (`use_sim_time`), `/scan`, `/imu` to `minicar_ros2_node.py` + `rosbag2` failure episode replay to `scenario_json`.
- **P3-3 Camera Intrinsics & Lens Distortion Calibration Tooling (Simulation-Only)**: Generate `checkerboard_9x6_25mm_A4.svg` and verify OpenCV pinhole/`plumb_bob` calibration recovery via synthetic `--self-test` aligned with `vehicles/minicar.json` (physical Sim-to-Real is out of scope).

---

## 3. Critical Risk Audit & Scope Cutoffs

| # | Risk | Mitigation |
| :-: | :--- | :--- |
| 1 | **Protobuf Windows DLL heap crash** | Strictly zero `repeated` fields; pack arrays in `bytes` and structured specs in JSON strings. |
| 2 | **RTX 5060 8 GB VRAM contention & pixel RL speed** | Separate UE capture and GPU training sequentially; run online PPO in `-nullrhi` `state_lidar` mode (`capture_camera=false`). |
| 3 | **Dual `SceneCapture2D` rendering overhead** | Gate `capture_depth` strictly for datagen (`E1/E6`); closed-loop V&V uses RGB + fast CPU `TwinScan2D` (`< 0.05 ms`). |
| 4 | **Data leakage in E6 Data Engine** | Physical split & SHA-256 manifest separating `val_holdout` (mining) and `final_holdout` (reporting). |
| 5 | **CI runner timeout / bloat** | Keep `pyproject.toml` base dependencies minimal (`numpy`, `pillow`, `twin-common`); isolate ML/RL/ONNX in optional extras. |
| 6 | **Scope creep** | **v2.0 MVP Cutoff**: Phase 0 + Phase 1 + P2-1 (E6) + P2-3 (BC vs DAgger) + P2-5 (ONNX). **v2.5 Extension**: P2-4 (PPO) + Phase 3. |

---

## 4. Target Role & Company Alignment
- **MORAI / InnoSimulation / UAI Networks**: UE5 C++ modular plugin (`TwinCore`), `TwinScan2D` LiDAR + RGB/Depth + lens distortion/noise, dynamic NPCs (IDM/Cut-in/pedestrian), OpenSCENARIO/OpenDRIVE export, ROS 2 Jazzy.
- **42dot / RideFlux (Sim Ops) / Hyundai V&V**: 24+ scenario automated V&V suite, CARLA/nuPlan metrics (`Driving Score`, `TTC`, `Jerk`), `0–150 ms` latency injection stress curves, R1 determinism & CI regression gates.
- **Infinig / AD Perception & Learning Teams**: Occlusion-aware auto-labeling + lane segmentation GT, controlled multi-seed DR ablation (E1/E5/E1b), E6 Data Engine loop, Modular vs BC vs DAgger(+PPO) policy benchmark, ONNX Runtime inference.
