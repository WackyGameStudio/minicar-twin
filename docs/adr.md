# Architecture Decision Records — MiniCar Twin

## ADR-001: Synchronous `TwinBridge Lockstep` gRPC Service vs Asynchronous Wall-Clock Tick
- **Context:** Offscreen camera rendering (`640x480`), YOLO inference (`~5-15 ms`), and variable Python/ROS step latencies would introduce non-deterministic physics drift if the car controller ran against wall-clock `DeltaSeconds`.
- **Decision:** Extended `TwinCore` (`v0.3.0`) with a dedicated `twin.bridge.v1.Lockstep` gRPC service (`ResetEpisode`, `StepAndObserve`). `AMiniCarGameMode::Tick()` drains `FTwinLockstepHub`, sets `UTwinVehicleMovementComponent::bAutoStep = false`, steps exact `StepHz = 200` substeps + `FMiniCarReferee::Step()` deterministically per request, renders `USceneCaptureComponent2D` LDR readback, and wakes the waiting RPC thread via `FEvent`. Zero `repeated` protobuf fields are used to respect the prebuilt Protobuf 25.1 Windows DLL heap boundary.
- **Consequences:** Frame-exact reproducibility across datagen, YOLO evaluation, and E4 closed-loop testing (`0.005 s/substep`), independent of host render speed.

## ADR-002: Shared Single-Source-of-Truth Track & Camera Projection Across UE5 and Python
- **Context:** Training synthetic perception models requires bounding boxes that match UE5's rendered pixels without manual labeling drift.
- **Decision:** Track layouts (`tracks/layouts/*.json`), styles (`tracks/styles/*.json`), and vehicle camera calibration (`vehicles/minicar.json`) follow identical coordinate conventions (`TwinFrames`: ROS REP-103 meters/radians <-> UE cm/degrees). `minicar_twin.datagen.projector` uses exact prop extents from `ATrackBuilder` and `FTwinCameraModel` extrinsics/intrinsics to generate YOLO bounding boxes automatically on capture.
- **Consequences:** Eliminates manual annotation noise and reveals physical camera FOV limits directly (e.g., upper-edge clipping of elevated traffic lights below ~0.95 m approach distance, driving our E4 stopping distance threshold).

## ADR-003: Unseen Holdout Track (`chicane` + `holdout` Style) for Domain Randomization Validation
- **Context:** Evaluating synthetic perception solely on held-out frames from the training track (`ring/default`) hides texture/lighting overfitting.
- **Decision:** Added an unseen closed S-curve chicane layout (`tracks/layouts/chicane.json`) and distinct cool slate vinyl style (`tracks/styles/holdout.json`) kept strictly out of training, comparing `yolo_base` (`ring/default`, fixed sun/exposure/mount) against `yolo_dr` (`default` + `train_dr`, randomized sun pitch/yaw, EV100 exposure, camera pitch, and lane pose).
- **Consequences:** Quantifies true out-of-distribution generalization on unseen geometry and materials (E5 + E4).

## ADR-004: Decoupled `minicar_ros2` Jazzy Bridge Node
- **Context:** Native ROS 2 RMW runs natively on Ubuntu 24.04 (`ROS 2 Jazzy`), while UE5 rendering runs on Windows.
- **Decision:** Implemented `ros2/minicar_ros2` (`ament_python`) translating ROS `/cmd_vel` (`geometry_msgs/Twist`) via bicycle kinematics (`atan2(omega * L, v)`) into Lockstep commands and publishing `/odom` (`nav_msgs/Odometry`), `/tf`, `/camera/image_raw` (`rgb8`), `/camera/camera_info`, `/scan` (`sensor_msgs/LaserScan`), and `/clock` (`rosgraph_msgs/Clock`), testable offline in CI with an in-process mock Lockstep client.
- **Consequences:** Standard ROS 2 nodes and tools (RViz2, rosbag2, Nav2 controllers) attach identically without coupling UE5 to ROS 2 binaries.

## ADR-005: `TwinCore v0.4.0` Additive Multi-Sensor Contract & Dynamic Traffic V&V Architecture
- **Context:** Phase 1 required 2D LiDAR scans, uint16 depth images, dynamic traffic (`LeadVehicle`, `Pedestrian`, `CutInVehicle`), CARLA-style V&V scoring, and deterministic capture flags without breaking existing `TwinCore v0.3.0` Lockstep clients or the Protobuf 25.1 Windows DLL `repeated`-field heap boundary.
- **Decision:** Extended `lockstep.proto` using only additive scalar/bytes/JSON fields (`scenario_json=14`, `capture_depth=5`, `capture_scan=6`, `scan_ranges_f32=21`, `scan_count=22`, `img_depth_u16=23`, `metrics_json=24`). `AMiniCarPawn` computes `TwinScan2D` rays against static track walls/props and 200 Hz `FDynamicTrafficManager` actors, captures `SCS_SceneDepth` into `uint16` mm buffers, and keeps `bAlwaysPersistRenderingState = true` under `SetDeterministicCapture` so UE5 `EyeAdaptation` (`AutoExposureBias = -12.5`) remains initialized while disabling TemporalAA, AntiAliasing, and MotionBlur.
- **Consequences:** Preserves full backward compatibility for Phase 0 clients while enabling 24-scenario V&V (`22/24 PASS`, `0` collisions), curvature-warped LiDAR AEB, and ASAM `.xodr`/`.xosc` export.

## ADR-006: Two-Tier Holdout Data Engine (E6) & Dual-Path IL/RL Training
- **Context:** Running `-RenderOffscreen` UE5 alongside CUDA training contends on the 8 GB RTX 5060 GPU, and mining perception failures directly on the final test split leaks evaluation data.
- **Decision:** Separated `val_holdout` (seed `303`, used solely for `mine_failures.py` clustering) from untouched `final_holdout` (seed `404`), and kept UE5 capture / `-nullrhi` RL stepping strictly sequential with CUDA PyTorch/Ultralytics training. Online PPO runs in `-nullrhi` `state_lidar` mode (`484 steps/s` @ 43-dim track-agnostic obs), while `VisLidarPolicyNet` trains offline on collected RGB+LiDAR datasets with 3 rounds of DAgger aggregation.
- **Consequences:** Eliminates VRAM crashes and holdout leakage; E6 boosts degraded-holdout `mAP@0.50:0.95` by `+6.50 pp`, and DAgger eliminates `Pure BC` off-track departures under perturbed starts (`0.4838 m -> 0.0798 m`).

## ADR-007: Ultralytics-Free ONNX Runtime Deployment & CI Import Isolation
- **Context:** Edge/ROS deployment and lightweight CI runners should not require PyTorch, Ultralytics, Gymnasium, or SB3 installed at runtime.
- **Decision:** Added `infer/onnx_runtime.py` exporting `yolo11n_minicar.onnx`, `dagger_policy.onnx` (static `(8, 10)->(3, 5)` adaptive pool equivalent for opset 17 parity), and `ppo_shaped.onnx` (explicit `clamp(-1, 1)` matching SB3 `predict()`), with pure-NumPy/Pillow letterbox + NMS wrappers (`OnnxYoloDetector`) and lazy heavy imports across all `minicar_twin` modules.
- **Consequences:** `1e-07` numerical parity, `2.47x–11.67x` CPU speedup, **6/6 E4 PASS** via pure `onnxruntime`, and CI tests stay green with minimal dependencies (`numpy`, `pillow`, `twin-common`).

## ADR-008: Optional Single-Track Dynamic Bicycle Model & SQLite `.db3` Log-to-Sim Replay
- **Context:** Phase 3 needed tire-slip and road-friction domain randomization (`CorneringStiffnessFront/Rear`, `RoadFrictionMu`) plus deterministic Log-to-Sim trace replay without regressing Phase 0–2 kinematic determinism or adding binary bag dependencies on Windows.
- **Decision:** Kept `bUseDynamicModel = false` as the default in `FTwinBicycleDynamicsConfig`, enabling single-track linear+tanh tire slip and low-speed kinematic blending only when requested via `ScenarioJson` (`use_dynamic_bicycle`, `road_friction_mu`). Built `vv/log_replay.py` directly on Python stdlib `sqlite3` using the ROS 2 `rosbag2` `topics`/`messages` schema (`.db3`) alongside `.jsonl`.
- **Consequences:** All existing Phase 0–2 deterministic tests remain unchanged while wet-road friction tests saturate stopping distance (`0.2450 -> 0.3996 m` at `mu=0.25`), UE5 tests reach `29/29`, and `.db3` Lockstep replay is bit-exact (`max_pos_err_m = 0.0`, `max_yaw_err_rad = 0.0`).
