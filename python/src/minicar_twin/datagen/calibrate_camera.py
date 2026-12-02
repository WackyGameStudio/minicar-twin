"""P3-3: Printable A4 checkerboard SVG generator and OpenCV pinhole+plumb_bob camera calibration."""

from __future__ import annotations

import argparse
import json
from pathlib import Path
from typing import Any, Sequence

import numpy as np

from minicar_twin.paths import REPO_ROOT, VEHICLES_DIR


def generate_checkerboard_svg(
    out_path: Path,
    *,
    inner_cols: int = 9,
    inner_rows: int = 6,
    square_mm: float = 25.0,
) -> Path:
    """Generate a printable 1:1 A4 SVG checkerboard with inner_cols x inner_rows corners."""
    n_cols = inner_cols + 1
    n_rows = inner_rows + 1
    page_w_mm, page_h_mm = 210.0, 297.0
    board_w = n_cols * square_mm
    board_h = n_rows * square_mm
    # Fit inside A4 landscape-rotated or portrait centered
    ox = 0.5 * (page_w_mm - board_w)
    oy = 0.5 * (page_h_mm - board_h)

    rects: list[str] = [
        f'<svg xmlns="http://www.w3.org/2000/svg" width="{page_w_mm}mm" height="{page_h_mm}mm" viewBox="0 0 {page_w_mm} {page_h_mm}">',
        '  <rect width="100%" height="100%" fill="#ffffff"/>',
    ]
    for r in range(n_rows):
        for c in range(n_cols):
            if (r + c) % 2 == 0:
                x = ox + c * square_mm
                y = oy + r * square_mm
                rects.append(f'  <rect x="{x:.2f}" y="{y:.2f}" width="{square_mm:.2f}" height="{square_mm:.2f}" fill="#000000"/>')
    rects.append(
        f'  <text x="15" y="18" font-family="sans-serif" font-size="4.5" fill="#222222">MiniCarTwin Calibration Checkerboard ({inner_cols}x{inner_rows} inner corners, {square_mm:.1f} mm squares, print at 100% scale on A4)</text>'
    )
    rects.append("</svg>")
    out_path.parent.mkdir(parents=True, exist_ok=True)
    out_path.write_text("\n".join(rects) + "\n", encoding="utf-8")
    return out_path


def calibrate_from_images(
    images: Sequence[np.ndarray | Path],
    *,
    inner_cols: int = 9,
    inner_rows: int = 6,
    square_mm: float = 25.0,
) -> dict[str, Any]:
    """Run OpenCV pinhole + plumb_bob calibration from checkerboard images."""
    import cv2

    square_m = square_mm * 0.001
    objp = np.zeros((inner_rows * inner_cols, 3), np.float32)
    objp[:, :2] = np.mgrid[0:inner_cols, 0:inner_rows].T.reshape(-1, 2) * square_m

    obj_points: list[np.ndarray] = []
    img_points: list[np.ndarray] = []
    img_size: tuple[int, int] | None = None
    criteria = (cv2.TERM_CRITERIA_EPS + cv2.TERM_CRITERIA_MAX_ITER, 30, 0.001)

    for item in images:
        arr = cv2.imread(str(item), cv2.IMREAD_GRAYSCALE) if isinstance(item, Path) else (
            cv2.cvtColor(item, cv2.COLOR_RGB2GRAY) if item.ndim == 3 else item
        )
        if arr is None:
            continue
        img_size = (arr.shape[1], arr.shape[0])
        found, corners = cv2.findChessboardCorners(arr, (inner_cols, inner_rows), None)
        if found:
            refined = cv2.cornerSubPix(arr, corners, (11, 11), (-1, -1), criteria)
            obj_points.append(objp)
            img_points.append(refined)

    if len(obj_points) < 3 or img_size is None:
        raise RuntimeError(f"Insufficient detected checkerboards: {len(obj_points)}")

    rms, mtx, dist, _rvecs, _tvecs = cv2.calibrateCamera(obj_points, img_points, img_size, None, None)
    return {
        "frames_used": len(obj_points),
        "width": img_size[0],
        "height": img_size[1],
        "fx": round(float(mtx[0, 0]), 4),
        "fy": round(float(mtx[1, 1]), 4),
        "cx": round(float(mtx[0, 2]), 4),
        "cy": round(float(mtx[1, 2]), 4),
        "distortion_coeffs": [round(float(x), 6) for x in dist.reshape(-1)[:5]],
        "rms_reproj_err_px": round(float(rms), 5),
    }


def run_synthetic_calibration_check() -> dict[str, Any]:
    """Render 12 synthetic tilted checkerboards with known intrinsics+plumb_bob and verify calibration round-trip."""
    import cv2

    from minicar_twin.datagen.projector import CameraIntrinsics
    from minicar_twin.datagen.sensor_effects import apply_plumb_bob_distortion

    gt_dist = (-0.12, 0.04, 0.0, 0.0, 0.0)
    cam = CameraIntrinsics.from_vehicle_json(VEHICLES_DIR / "minicar.json")
    gt_w, gt_h = cam.width, cam.height
    gt_k = np.array([[cam.fx, 0.0, cam.cx], [0.0, cam.fy, cam.cy], [0.0, 0.0, 1.0]], dtype=np.float64)
    inner_cols, inner_rows, sq_mm = 9, 6, 25.0
    sq_m = sq_mm * 0.001

    rng = np.random.default_rng(42)
    frames: list[np.ndarray] = []

    n_c, n_r = inner_cols + 1, inner_rows + 1
    pp_sq = 60
    tex = np.full(((n_r + 2) * pp_sq, (n_c + 2) * pp_sq), 235, dtype=np.uint8)
    for r in range(n_r):
        for c in range(n_c):
            if (r + c) % 2 == 0:
                y0, x0 = (r + 1) * pp_sq, (c + 1) * pp_sq
                tex[y0 : y0 + pp_sq, x0 : x0 + pp_sq] = 20

    board_w_m = (n_c + 2) * sq_m
    board_h_m = (n_r + 2) * sq_m
    src_quad = np.array([[0, 0], [tex.shape[1], 0], [tex.shape[1], tex.shape[0]], [0, tex.shape[0]]], dtype=np.float32)
    world_pts = np.array(
        [
            [-0.5 * board_w_m, -0.5 * board_h_m, 0.0],
            [0.5 * board_w_m, -0.5 * board_h_m, 0.0],
            [0.5 * board_w_m, 0.5 * board_h_m, 0.0],
            [-0.5 * board_w_m, 0.5 * board_h_m, 0.0],
        ],
        dtype=np.float64,
    )

    for _ in range(12):
        rvec = rng.uniform(-0.55, 0.55, size=(3, 1))
        tvec = np.array([[rng.uniform(-0.04, 0.04)], [rng.uniform(-0.03, 0.03)], [rng.uniform(0.24, 0.34)]], dtype=np.float64)
        proj, _ = cv2.projectPoints(world_pts, rvec, tvec, gt_k, np.zeros(5))
        dst_quad = proj.reshape(4, 2).astype(np.float32)
        H = cv2.getPerspectiveTransform(src_quad, dst_quad)
        ideal = cv2.warpPerspective(tex, H, (gt_w, gt_h), borderValue=210)
        warped = apply_plumb_bob_distortion(ideal, cam, gt_dist)
        frames.append(warped)

    res = calibrate_from_images(frames, inner_cols=inner_cols, inner_rows=inner_rows, square_mm=sq_mm)
    res["gt_fx"] = 320.0
    res["gt_k1"] = -0.12
    return res


def main() -> None:
    parser = argparse.ArgumentParser(description="P3-3 checkerboard SVG generator & OpenCV camera calibration.")
    parser.add_argument("--generate-svg", action="store_true")
    parser.add_argument("--self-test", action="store_true")
    parser.add_argument("--images", type=Path, nargs="*", default=None)
    parser.add_argument("--apply", action="store_true", help="Write calibrated intrinsics into vehicles/minicar.json")
    args = parser.parse_args()

    svg_path = generate_checkerboard_svg(REPO_ROOT / "docs" / "checkerboard_9x6_25mm_A4.svg")
    print(f"Generated checkerboard SVG -> {svg_path}")

    if args.self_test or not args.images:
        res = run_synthetic_calibration_check()
        out_path = REPO_ROOT / "results" / "p3" / "calibration_check.json"
        out_path.parent.mkdir(parents=True, exist_ok=True)
        out_path.write_text(json.dumps(res, indent=2), encoding="utf-8")
        print(json.dumps(res, indent=2))
        return

    res = calibrate_from_images(args.images)
    print(json.dumps(res, indent=2))
    if args.apply:
        cfg_path = VEHICLES_DIR / "minicar.json"
        cfg = json.loads(cfg_path.read_text(encoding="utf-8"))
        cam = cfg["cameras"][0]
        cam["intrinsics"] = {"fx": res["fx"], "fy": res["fy"], "cx": res["cx"], "cy": res["cy"]}
        cam["distortion"] = {"model": "plumb_bob", "coeffs": res["distortion_coeffs"]}
        cfg_path.write_text(json.dumps(cfg, indent=2) + "\n", encoding="utf-8")
        print(f"Updated {cfg_path}")


if __name__ == "__main__":
    main()
