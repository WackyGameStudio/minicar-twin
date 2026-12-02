# Phase 2 P2-4: Online PPO RL (-nullrhi State+LiDAR) & Reward Hacking Ablation

- **UE5 `-nullrhi` Throughput:** `484.36 steps/s` (`24.22x` real-time @ 20 Hz)

## Zero-Shot Evaluation on Unseen `chicane` (4 Dynamic/Static Scenarios)

| Policy | Mean Driving Score | Mean Route Completion | Mean Lat Err (m) | Mean Max Jerk | Collisions | Off-Track |
|---|---:|---:|---:|---:|---:|---:|
| `ppo_naive` | 1.0000 | 1.0000 | 0.2597 | 400.00 | 0 | 0 |
| `ppo_shaped` | 0.6367 | 0.7733 | 0.0294 | 900.00 | 2 | 0 |
