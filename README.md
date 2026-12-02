# MiniCar Twin

1/10-scale front-steer mini-car digital twin in **Unreal Engine 5.8** (`C++` + `TwinCore v0.3.0`) with deterministic synchronous `Lockstep` gRPC simulation, analytical 3D->2D synthetic YOLO dataset generation, domain randomization evaluation (`ring` -> unseen `chicane`), closed-loop CV + YOLO driving with an automated C++ referee, and a **ROS 2 Jazzy** bridge (`ros2/minicar_ros2`).

> **Scope notice:** Pure simulation testbed (`StepHz = 200`, kinematic bicycle dynamics + `USceneCaptureComponent2D` LDR readback). Real physical 1/10 RC hardware tests are not claimed or included.

## Architecture

- **`Plugins/TwinCore` (`v0.3.0` @ `304d3ad`)**: Shared `TwinCommon` (ROS REP-103 ↔ UE frame transforms), `TwinVehicle` (deterministic kinematic bicycle model), `TwinSensors` (`FTwinCameraModel`), and `TwinBridge` (gRPC `SimControl`, `Relay`, and synchronous `Lockstep` hub).
- **`Source/MiniCarTwin` (`C++`)**:
  - `ATrackBuilder`: Procedural track mat (`ring`, unseen `chicane`), emissive `traffic_light` (`red`/`green`) & runtime `hazard` control, DirectionalLight + PostProcess manual exposure DR.
  - `AMiniCarPawn`: Calibrated front camera + `USceneCaptureComponent2D` (`640x480` RGB readback), external pose/pitch control, kinematic bicycle movement.
  - `FMiniCarReferee`: Deterministic substep evaluator for progress, laps, off-track departures, red-light crossings, stop-sign dwells, and hazard collisions.
  - `AMiniCarGameMode`: Drains `FTwinLockstepHub` inside `Tick()` (`bAutoStep = false`) so simulation advances strictly per client step.
- **`python/src/minicar_twin`**:
  - `track/`: Parametric closed-loop geometry & 4096×3072 mat baking (`ring/default`, `ring/train_dr`, `chicane/holdout`).
  - `datagen/`: Exact 3D->2D YOLO box projector (`projector.py`), UE5 offscreen capture (`generate.py`), and `YOLO11n` base vs DR training/evaluation (`train_eval.py`).
  - `drive/`: Classical CV lane-center Pure Pursuit (`lane_cv.py`), perception + FSM agent (`agent.py`), and 6-scenario closed-loop evaluator (`run_e4.py`).
- **`ros2/minicar_ros2`**: ROS 2 Jazzy `ament_python` bridge (`minicar_ros2_node`) translating `/cmd_vel` (`Twist`) into Lockstep commands and publishing `/odom`, `/tf`, `/camera/image_raw` (`rgb8`), and `/camera/camera_info`.

## Verified Results (v1.0)

- **UE5 Automation Tests (`TwinCore+MiniCarTwin`)**: **26/26 passed** (`exit code 0`, including `MiniCarTwin.Referee.RulesAndViolations` and `TwinCore.TwinBridge.LockstepHub.EnqueueDrainAndComplete`).
- **Python Tests**: **35 passed** (`minicar-twin/python/tests`) + **6 passed, 1 skipped (optional mqtt)** (`TwinCore/python/tests`).
- **E1 & E5 Perception (RTX 5060 CUDA, YOLO11n, 25 epochs, unseen `chicane/holdout` eval)**:
  - `yolo_base` (`ring/default` -> `chicane/holdout`): `mAP@0.50 = 0.9645`, `mAP@0.50:0.95 = 0.8737`, `Precision = 0.9570`
  - `yolo_dr` (`ring/default + train_dr` -> `chicane/holdout`): **`mAP@0.50 = 0.9678`**, **`mAP@0.50:0.95 = 0.9109` (`+3.72 pp`)**, **`Precision = 0.9813` (`+2.43 pp`)**
- **E4 Closed-Loop Auto-Referee Batch**: **2/6 strict pass** (`ring_hazard_stop` PASS, `chicane_unseen_hazard_stop` PASS; `chicane_unseen_clear_lap` completed full `18.63 m` unseen lap with `max_lane_error = 0.0918 m` and `0` collisions; stop-sign dwell window vs camera FOV clipping and North curve wall edge failure modes documented in [`docs/experiments.md`](docs/experiments.md)).
- **ROS 2 Jazzy (`minicar_ros2`)**: `colcon build` & `colcon test` passed (**2 tests, 0 failures**).

See [`docs/experiments.md`](docs/experiments.md) and [`docs/adr.md`](docs/adr.md) for full tables, charts, and architecture decisions.

## Media & Visual Verification

**Demo Video (27 s H.264):** [docs/media/minicar_twin_demo.mp4](docs/media/minicar_twin_demo.mp4)

| Training Track (`ring/default`) | Unseen Holdout (`chicane/holdout`) |
| :---: | :---: |
| ![Training Track Chase](docs/images/a_track_v0_chase.jpg) | ![Unseen Chicane Chase](docs/images/chicane_chase.jpg) |

![Domain Randomization 2x3 Comparison](docs/images/dr_comparison_grid.png)

![E5 Domain Randomization Ablation](docs/images/e5_dr_ablation.png)

| Unseen `chicane/holdout` Closed-Loop Lap (18.63 m) | Red-to-Green Cycle & Hazard Emergency Stop |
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
# Generates train_base (240), train_dr (340), holdout_eval (120) directly from offscreen UE5
uv run python -m minicar_twin.datagen.generate --launch-ue

# Train YOLO11n base vs DR on GPU and evaluate on unseen chicane/holdout
python -m minicar_twin.datagen.train_eval --epochs 25 --model yolo11n.pt

# Run 6-scenario closed-loop Lockstep batch against FMiniCarReferee
python -m minicar_twin.drive.run_e4 --launch-ue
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
- [x] `minicar_ros2` Jazzy bridge (`colcon test` verified) & GitHub Actions CI
