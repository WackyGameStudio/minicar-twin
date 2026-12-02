"""Pure-NumPy camera lens distortion (OpenCV plumb_bob) and sensor degradation models."""

from __future__ import annotations

import math
from typing import Sequence

import numpy as np

from minicar_twin.datagen.projector import CameraIntrinsics


def _distort_norm(x: np.ndarray, y: np.ndarray, k1: float, k2: float, p1: float, p2: float, k3: float) -> tuple[np.ndarray, np.ndarray]:
    r2 = x * x + y * y
    radial = 1.0 + k1 * r2 + k2 * r2 * r2 + k3 * r2 * r2 * r2
    xd = x * radial + 2.0 * p1 * x * y + p2 * (r2 + 2.0 * x * x)
    yd = y * radial + p1 * (r2 + 2.0 * y * y) + 2.0 * p2 * x * y
    return xd, yd


def distort_pixel_coords(
    u: np.ndarray,
    v: np.ndarray,
    cam: CameraIntrinsics,
    coeffs: Sequence[float],
) -> tuple[np.ndarray, np.ndarray]:
    """Forward-distort ideal pinhole pixel coordinates (u, v) using plumb_bob (k1, k2, p1, p2, k3)."""
    c = [float(coeffs[i]) if i < len(coeffs) else 0.0 for i in range(5)]
    if all(abs(val) < 1e-12 for val in c):
        return np.asarray(u, dtype=np.float64), np.asarray(v, dtype=np.float64)
    x = (np.asarray(u, dtype=np.float64) - cam.cx) / cam.fx
    y = (np.asarray(v, dtype=np.float64) - cam.cy) / cam.fy
    xd, yd = _distort_norm(x, y, c[0], c[1], c[2], c[3], c[4])
    return xd * cam.fx + cam.cx, yd * cam.fy + cam.cy


def apply_plumb_bob_distortion(
    img: np.ndarray,
    cam: CameraIntrinsics,
    coeffs: Sequence[float],
    *,
    nearest: bool = False,
) -> np.ndarray:
    """Warp an ideal pinhole image/mask into an OpenCV plumb_bob distorted frame (pure NumPy)."""
    c = [float(coeffs[i]) if i < len(coeffs) else 0.0 for i in range(5)]
    if all(abs(val) < 1e-12 for val in c):
        return img.copy()

    k1, k2, p1, p2, k3 = c
    h, w = img.shape[:2]
    us = np.arange(w, dtype=np.float64)
    vs = np.arange(h, dtype=np.float64)
    ug, vg = np.meshgrid(us, vs)

    xd = (ug - cam.cx) / cam.fx
    yd = (vg - cam.cy) / cam.fy

    # Fixed-point inverse of Brown-Conrady distortion (converges in ~5 iterations)
    x = xd.copy()
    y = yd.copy()
    for _ in range(6):
        r2 = x * x + y * y
        radial = 1.0 + k1 * r2 + k2 * r2 * r2 + k3 * r2 * r2 * r2
        dx_t = 2.0 * p1 * x * y + p2 * (r2 + 2.0 * x * x)
        dy_t = p1 * (r2 + 2.0 * y * y) + 2.0 * p2 * x * y
        x = (xd - dx_t) / np.where(np.abs(radial) > 1e-6, radial, 1.0)
        y = (yd - dy_t) / np.where(np.abs(radial) > 1e-6, radial, 1.0)

    src_u = x * cam.fx + cam.cx
    src_v = y * cam.fy + cam.cy
    valid = (src_u >= 0.0) & (src_u <= (w - 1.0)) & (src_v >= 0.0) & (src_v <= (h - 1.0))

    if nearest or img.ndim == 2:
        ui = np.clip(np.rint(src_u), 0, w - 1).astype(np.int32)
        vi = np.clip(np.rint(src_v), 0, h - 1).astype(np.int32)
        out = img[vi, ui].copy()
        out[~valid] = 0
        return out

    u0 = np.clip(np.floor(src_u), 0, w - 2).astype(np.int32)
    v0 = np.clip(np.floor(src_v), 0, h - 2).astype(np.int32)
    du = (src_u - u0)[..., None]
    dv = (src_v - v0)[..., None]

    i00 = img[v0, u0].astype(np.float32)
    i10 = img[v0, u0 + 1].astype(np.float32)
    i01 = img[v0 + 1, u0].astype(np.float32)
    i11 = img[v0 + 1, u0 + 1].astype(np.float32)
    interp = (1.0 - du) * (1.0 - dv) * i00 + du * (1.0 - dv) * i10 + (1.0 - du) * dv * i01 + du * dv * i11
    interp[~valid] = 0.0
    return np.clip(np.rint(interp), 0, 255).astype(np.uint8)


def apply_camera_degradation(
    rgb: np.ndarray,
    rng: np.random.Generator,
    *,
    noise_std: float = 0.0,
    fog_density: float = 0.0,
    depth_m: np.ndarray | None = None,
    fog_color: tuple[int, int, int] = (205, 212, 220),
    motion_blur_px: int = 0,
) -> np.ndarray:
    """Apply deterministic motion blur, depth-based exponential fog, and sensor noise."""
    out = rgb.astype(np.float32)

    if motion_blur_px >= 2:
        k = int(motion_blur_px)
        acc = np.zeros_like(out)
        half = k // 2
        for shift in range(-half, -half + k):
            acc += np.roll(out, shift=shift, axis=1)
        out = acc / float(k)

    if fog_density > 0.0:
        if depth_m is not None:
            d = np.clip(depth_m.astype(np.float32), 0.0, 12.0)
        else:
            # Fallback vertical perspective depth proxy when SceneDepth is not requested
            h = out.shape[0]
            rows = np.linspace(4.5, 0.4, h, dtype=np.float32)[:, None]
            d = np.broadcast_to(rows, out.shape[:2])
        trans = np.exp(-float(fog_density) * d)[..., None]
        fog_vec = np.asarray(fog_color, dtype=np.float32).reshape(1, 1, 3)
        out = out * trans + fog_vec * (1.0 - trans)

    if noise_std > 0.0:
        out += rng.normal(0.0, float(noise_std), size=out.shape).astype(np.float32)

    return np.clip(np.rint(out), 0, 255).astype(np.uint8)
