# Phase 2 P2-5: ONNX Export, Parity & Latency Benchmark

- **DAgger IL Tensor Max Abs Diff:** `1.00e-07`
- **PPO State Actor Max Abs Diff:** `1.00e-07`
- **Closed-Loop DrivingScore Parity (`ring/default_lead_slow`):** Torch `0.5603` vs ONNX `0.5603` (`|Δ| = 0.0000`)

| Model | PyTorch CPU p50 (ms) | ONNX CPU p50 (ms) | Speedup |
|---|---:|---:|---:|
| `YOLO11n` (480x480) | 83.53 | 33.85 | 2.47x |
| `DAgger Vis+LiDAR IL` | 2.877 | 0.246 | 11.67x |
| `PPO-Shaped State Actor` | 0.555 | 0.072 | 7.68x |
