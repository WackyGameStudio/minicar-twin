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
- **Decision:** Implemented `ros2/minicar_ros2` (`ament_python`) translating ROS `/cmd_vel` (`geometry_msgs/Twist`) via bicycle kinematics (`atan2(omega * L, v)`) into Lockstep commands and publishing `/odom` (`nav_msgs/Odometry`), `/tf`, `/camera/image_raw` (`rgb8`), and `/camera/camera_info`, testable offline in CI with an in-process mock Lockstep client.
- **Consequences:** Standard ROS 2 nodes and tools (RViz2, rosbag2, Nav2 controllers) attach identically without coupling UE5 to ROS 2 binaries.
