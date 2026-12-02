# Experiments & Verification — MiniCar Twin v1.0

All experiments run deterministically against **Unreal Engine 5.8** (`MiniCarTwin` C++ + `TwinCore v0.3.0`) over the synchronous `twin.bridge.v1.Lockstep` gRPC interface (`0.005 s` physics substep at `StepHz = 200`), with camera pixels captured directly from `USceneCaptureComponent2D` (`640x480`, `SCS_FinalColorLDR`).

## 1. Synthetic Dataset Generation (`minicar_twin.datagen.generate`)

Exact 3D->2D YOLO bounding boxes are projected analytically from `ATrackBuilder` prop bounds and `FTwinCameraModel` (`vehicles/minicar.json`, `640x480`, `fx=fy=320`, `mount_pitch=20°`). Track manifests and class counts (`results/datagen/manifest.json`):

| Split | Layout / Style | Frames | `traffic_light_red` | `traffic_light_green` | `sign_stop` | `hazard` | Mean Luma Range |
|---|---|---:|---:|---:|---:|---:|---|
| `train_base` | `ring` / `default` (fixed sun/EV/pitch) | 240 | 36 | 31 | 54 | 100 | 125.64 – 162.93 |
| `train_dr` | `ring` / `default` + `train_dr` (DR sun/EV/pitch/pose) | 340 | 45 | 44 | 79 | 117 | 73.69 – 179.16 |
| `holdout_eval` | `chicane` / `holdout` (unseen S-curve & slate style) | 120 | 14 | 10 | 32 | 46 | 75.75 – 151.07 |

![Domain randomization 2x3 comparison across base, DR, and unseen holdout](images/dr_comparison_grid.png)

![Domain-randomized training sample on ring](images/datagen_dr_sample.png)

![Unseen holdout evaluation sample on chicane](images/datagen_holdout_sample.png)

## 2. E1 & E5: Perception Benchmark & Domain Randomization Ablation

Both models (`yolo11n.pt`, `25 epochs`, `imgsz=480`, `batch=16`, `seed=42`) were trained on an **NVIDIA GeForce RTX 5060 Laptop GPU (8 GB)** (`PyTorch 2.11.0+cu128`, `Ultralytics 8.4.225`) and evaluated on the strictly unseen `chicane/holdout` set (`results/e1/`, `results/e5/`):

| Model | Eval Split | mAP@0.50 | mAP@0.50:0.95 | Precision | Recall | Inference (ms/img) |
|---|---|---:|---:|---:|---:|---:|
| `yolo_base` | `ring/default` (in-domain val) | 1.0000 | 0.9614 | 0.9753 | 1.0000 | 3.79 |
| `yolo_base` | `chicane/holdout` (unseen) | 0.9645 | 0.8737 | 0.9570 | 0.9569 | 2.06 |
| `yolo_dr` | `chicane/holdout` (unseen) | **0.9678** | **0.9109** | **0.9813** | 0.9521 | 1.20 |

Per-class AP@0.50 on unseen `chicane/holdout` (`yolo_base` → `yolo_dr`):
- `traffic_light_red`: `0.9901` → **`1.0000`** (`+0.0099`)
- `sign_stop`: `0.9967` → **`1.0000`** (`+0.0033`)
- `traffic_light_green`: `0.9010` → `0.9010` (`0.0000`)
- `hazard`: `0.9703` → `0.9703` (`0.0000`)

**Finding:** Removing domain randomization overfits box localization to fixed lighting/floor contrast (`mAP@0.50:0.95` drops from `0.9614` to `0.8737` on unseen `chicane/holdout`), whereas lighting, exposure, camera-pitch, and mat-style randomization recovers **`+3.72 pp` `mAP@0.50:0.95` (`0.9109`)** and **`+2.43 pp` Precision (`0.9813`)**.

![E5 Domain Randomization Ablation](images/e5_dr_ablation.png)

## 3. E4: Closed-Loop Vision + YOLO Auto-Referee Batch

Evaluated the closed-loop perception stack (`minicar_twin.drive.lane_cv` classical lane-center Pure Pursuit + `yolo_dr` CPU inference + stop/wait FSM) inside live UE5 offscreen Lockstep against C++ `FMiniCarReferee` (`results/e4/summary.md`):

| Scenario | Layout / Style | Goal | Passed | Time (s) | Progress (m) | Max Lane Err (m) | Infractions | Modes Triggered |
|---|---|---|---:|---:|---:|---:|---|---|
| `ring_clear_lap` | `ring/default` | lap | FAIL | 15.35 | 8.52 | 0.3248 | `off_track` | `CRUISE` |
| `ring_red_to_green_cycle` | `ring/default` | lap | FAIL | 20.10 | 8.72 | 0.3285 | `off_track` | `CRUISE, RED_LIGHT_WAIT` |
| `ring_stop_sign_pause` | `ring/default` | progress | FAIL | 5.95 | 3.02 | 0.0380 | `stop_sign` | `CRUISE, STOP_SIGN_APPROACH, STOP_SIGN_DWELL, STOP_SIGN_GO` |
| `ring_hazard_stop` | `ring/default` | stop_hazard | **PASS** | 6.05 | 0.94 | 0.0841 | none | `CRUISE, HAZARD_STOP` |
| `chicane_unseen_clear_lap` | `chicane/holdout` | lap | FAIL | 34.35 | 18.63 | 0.0918 | `stop_sign` | `CRUISE, STOP_SIGN_APPROACH, STOP_SIGN_DWELL, STOP_SIGN_GO` |
| `chicane_unseen_hazard_stop` | `chicane/holdout` | stop_hazard | **PASS** | 6.05 | 1.22 | 0.0693 | none | `CRUISE, HAZARD_STOP` |

![E4 closed-loop perception overlay](images/e4_closed_loop.png)

![E4 unseen chicane holdout full lap](media/minicar_chicane_lap.gif)

![E4 red-to-green wait and unseen hazard stop](media/minicar_red_light_and_hazard.gif)

**Diagnosis of Observed Failure Modes (2/6 strict pass):**
- Both hazard emergency stops (`ring_hazard_stop`, `chicane_unseen_hazard_stop`) passed with `0` collisions and `< 8.5 cm` lane error; red-to-green signal wait (`ring_red_to_green_cycle`) stopped cleanly (`min_speed = 0.0`, `red_light_violation = false`) and cleared curves 1 & 2; and `chicane_unseen_clear_lap` completed a full **`18.63 m` unseen S-curve lap** purely from camera frames (`max_lane_error = 0.0918 m`, `off_track = false`).
- **Stop-sign distance mismatch (`ring_stop_sign_pause`, `chicane_unseen_clear_lap`):** The FSM halted (`v = 0.0`, `0.65 s` dwell) slightly upstream (`~1.55 m`) of the `1.50 m` referee dwell window due to upward clipping of elevated signs (`z = 0.36 m`) under `20°` camera pitch, triggering `stop_sign_violation` upon crossing.
- **`ring` North-straight Curve-2 exit (`s ≈ 8.9 m`):** In `ring_clear_lap` and `ring_red_to_green_cycle`, exiting Curve 2 exposed a bright white wall band along the outer edge ROI (`y ≈ 288`), deflecting single-line fallback off-track.

## 4. ROS 2 Jazzy Bridge (`ros2/minicar_ros2`)

Built and verified natively under **WSL2 Ubuntu 24.04 / ROS 2 Jazzy**:
- `colcon build --packages-select minicar_ros2`: finished cleanly
- `colcon test --packages-select minicar_ros2`: **2 tests, 0 errors, 0 failures, 0 skipped** (validates Twist->bicycle kinematics conversion, `/cmd_vel` subscription, and `/odom`, `/camera/image_raw`, `/camera/camera_info`, `/tf` publishing against mock `TwinLockstepClient`).
