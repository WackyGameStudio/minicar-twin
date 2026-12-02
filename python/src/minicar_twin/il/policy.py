"""End-to-end Vision + 2D LiDAR neural policy and pure-NumPy/Pillow preprocessor."""

from __future__ import annotations

import numpy as np
from PIL import Image

from minicar_twin.rl.gym_env import LIDAR_BINS, MAX_SPEED_MPS, MAX_STEER_RAD, downsample_lidar_36

POLICY_VEC_DIM = LIDAR_BINS + 2  # 36 LiDAR bins + [speed / 0.80, prev_steer / 0.45] = 38


def preprocess_rgb_for_policy(rgb: np.ndarray) -> np.ndarray:
    """Resize uint8 HxWx3 RGB frame to (3, 60, 80) float32 normalized in [0, 1]."""
    if rgb.shape[:2] != (60, 80):
        arr = np.asarray(Image.fromarray(rgb, mode="RGB").resize((80, 60), Image.BILINEAR), dtype=np.float32)
    else:
        arr = rgb.astype(np.float32)
    return np.transpose(arr / 255.0, (2, 0, 1)).copy()


def build_il_vec(scan_ranges: np.ndarray | None, speed: float, prev_steer: float) -> np.ndarray:
    """Build 38-dim (LiDAR + speed + prev_steer) policy input vector (no privileged GT)."""
    bins = downsample_lidar_36(scan_ranges)
    extra = np.array(
        [
            np.clip(float(speed) / 0.80, -1.0, 2.0),
            np.clip(float(prev_steer) / MAX_STEER_RAD, -1.5, 1.5),
        ],
        dtype=np.float32,
    )
    return np.concatenate([bins, extra]).astype(np.float32)


def actions_to_targets(speed_mps: float, steer_rad: float) -> np.ndarray:
    """Map continuous (speed_mps, steer_rad) to normalized [-1, 1] tanh targets."""
    sp = float(np.clip(2.0 * (speed_mps / MAX_SPEED_MPS) - 1.0, -1.0, 1.0))
    st = float(np.clip(steer_rad / MAX_STEER_RAD, -1.0, 1.0))
    return np.array([sp, st], dtype=np.float32)


def targets_to_cmd(pred: np.ndarray) -> tuple[float, float]:
    """Map normalized [-1, 1] policy output back to physical (speed_mps, steer_rad)."""
    p = np.asarray(pred, dtype=np.float32).reshape(-1)
    speed_mps = float(np.clip(0.5 * (float(p[0]) + 1.0), 0.0, 1.0) * MAX_SPEED_MPS)
    steer_rad = float(np.clip(float(p[1]), -1.0, 1.0) * MAX_STEER_RAD)
    return speed_mps, steer_rad


def build_vis_lidar_policy_net():
    """Construct compact PyTorch RGB + LiDAR end-to-end driving network (~85K params)."""
    import torch
    import torch.nn as nn

    class VisLidarPolicyNet(nn.Module):
        def __init__(self) -> None:
            super().__init__()
            self.cnn = nn.Sequential(
                nn.Conv2d(3, 16, kernel_size=5, stride=2, padding=2),  # 30x40
                nn.ReLU(),
                nn.Conv2d(16, 32, kernel_size=3, stride=2, padding=1),  # 15x20
                nn.ReLU(),
                nn.Conv2d(32, 48, kernel_size=3, stride=2, padding=1),  # 8x10
                nn.ReLU(),
                nn.AdaptiveAvgPool2d((3, 5)),
                nn.Flatten(),
                nn.Linear(48 * 15, 64),
                nn.ReLU(),
            )
            self.vec_mlp = nn.Sequential(
                nn.Linear(POLICY_VEC_DIM, 64),
                nn.ReLU(),
                nn.Linear(64, 64),
                nn.ReLU(),
            )
            self.head = nn.Sequential(
                nn.Linear(128, 64),
                nn.ReLU(),
                nn.Linear(64, 2),
                nn.Tanh(),
            )

        def forward(self, rgb: torch.Tensor, vec: torch.Tensor) -> torch.Tensor:
            f_img = self.cnn(rgb)
            f_vec = self.vec_mlp(vec)
            return self.head(torch.cat([f_img, f_vec], dim=-1))

    return VisLidarPolicyNet()
