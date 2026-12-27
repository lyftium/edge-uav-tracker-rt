"""Unit tests for the pure-Python VIO front-end, calibration, and obstruction detector."""

from __future__ import annotations

import math
import random
from pathlib import Path

import pytest

from edge_uav_tracker.vio_frontend import (
    CameraIntrinsics,
    _box_blur,
    _make_textured_grid,
    detect_optical_obstruction,
    ransac_translation_homography,
    run_vio_frontend_benchmark,
)


def test_brown_conrady_roundtrip_and_invalid_depth() -> None:
    cam = CameraIntrinsics(
        fx=721.5377,
        fy=721.5377,
        cx=609.5593,
        cy=172.8540,
        k1=-0.28,
        k2=0.07,
        p1=0.001,
        p2=-0.001,
        k3=-0.01,
    )
    rng = random.Random(7)
    for _ in range(50):
        x = rng.uniform(-5.0, 5.0)
        y = rng.uniform(-2.0, 2.0)
        z = rng.uniform(8.0, 30.0)
        u, v = cam.project_point(x, y, z)
        xn, yn = cam.undistort_point(u, v)
        err_px = math.hypot((xn - x / z) * cam.fx, (yn - y / z) * cam.fy)
        assert err_px < 1e-4

    with pytest.raises(ValueError):
        cam.project_point(1.0, 1.0, 0.0)
    with pytest.raises(ValueError):
        cam.project_point(1.0, 1.0, -3.0)


def test_kitti_calib_parse() -> None:
    calib_path = (
        Path(__file__).resolve().parents[1]
        / "src"
        / "edge_uav_tracker"
        / "data"
        / "kitti-0000"
        / "calib.txt"
    )
    cam = CameraIntrinsics.from_kitti_calib(calib_path.read_text(encoding="utf-8"))
    assert cam.fx == pytest.approx(721.5377, abs=1e-4)
    assert cam.fy == pytest.approx(721.5377, abs=1e-4)
    assert cam.cx == pytest.approx(609.5593, abs=1e-4)
    assert cam.cy == pytest.approx(172.8540, abs=1e-4)

    with pytest.raises(ValueError):
        CameraIntrinsics.from_kitti_calib("P9: 1 2 3\n")


def test_ransac_rejects_outliers_and_recovers_motion() -> None:
    rng = random.Random(123)
    theta = 0.05
    scale = 1.02
    tx, ty = 8.5, -4.2
    ca, sa = math.cos(theta) * scale, math.sin(theta) * scale

    pts_prev: list[tuple[float, float]] = []
    pts_curr: list[tuple[float, float]] = []
    gt_inliers: list[bool] = []
    for _ in range(30):
        px, py = rng.uniform(50, 1000), rng.uniform(50, 600)
        pts_prev.append((px, py))
        pts_curr.append((ca * px - sa * py + tx + rng.gauss(0, 0.4), sa * px + ca * py + ty + rng.gauss(0, 0.4)))
        gt_inliers.append(True)
    for _ in range(20):  # 40% outliers
        px, py = rng.uniform(50, 1000), rng.uniform(50, 600)
        pts_prev.append((px, py))
        pts_curr.append((px + rng.uniform(-120, 120), py + rng.uniform(-120, 120)))
        gt_inliers.append(False)

    res = ransac_translation_homography(pts_prev, pts_curr, threshold_px=2.0, iterations=120, seed=42)
    mask = res["inlier_mask"]
    tp = sum(1 for p, g in zip(mask, gt_inliers) if p and g)
    tn = sum(1 for p, g in zip(mask, gt_inliers) if not p and not g)
    assert tp / 30 >= 0.95
    assert tn / 20 >= 0.90
    assert res["rmse_px"] < 1.5
    assert abs(res["dtheta_rad"] - theta) < 0.01
    assert abs(res["scale"] - scale) < 0.02


def test_detect_optical_obstruction_states() -> None:
    rng = random.Random(99)
    clear = _make_textured_grid(24, 24, rng)
    assert detect_optical_obstruction(clear)["state"] == "CLEAR"
    assert detect_optical_obstruction(clear)["obstructed"] is False

    dark = [[5.0 for _ in range(24)] for _ in range(24)]
    out_dark = detect_optical_obstruction(dark)
    assert out_dark["state"] == "OCCLUDED"
    assert out_dark["obstructed"] is True

    partial = _make_textured_grid(24, 24, rng)
    for y in range(12):
        for x in range(12):
            partial[y][x] = 6.0
    out_partial = detect_optical_obstruction(partial)
    assert out_partial["state"] == "OCCLUDED"
    assert out_partial["obstructed"] is True

    blurred = _box_blur(_make_textured_grid(24, 24, rng), passes=4)
    out_blur = detect_optical_obstruction(blurred)
    assert out_blur["state"] == "BLURRED"
    assert out_blur["obstructed"] is True

    glare = [[252.0 for _ in range(24)] for _ in range(24)]
    out_glare = detect_optical_obstruction(glare)
    assert out_glare["state"] == "SATURATED"
    assert out_glare["obstructed"] is True


def test_run_vio_frontend_benchmark_deterministic() -> None:
    r1 = run_vio_frontend_benchmark(seed=2026)
    r2 = run_vio_frontend_benchmark(seed=2026)
    assert r1["schema"] == "edge_uav_tracker.vio_frontend_receipt.v1"
    assert r1["calibration"]["roundtrip_rmse_px"] == r2["calibration"]["roundtrip_rmse_px"]
    assert r1["calibration"]["roundtrip_max_px"] < 1e-4
    assert r1["ransac"]["precision"] >= 0.95
    assert r1["ransac"]["recall"] >= 0.95
    assert r1["obstruction"]["accuracy"] >= 0.95
    assert r1["obstruction"]["false_negatives"] == 0
    assert r1["latency_ms"]["p50"] >= 0.0
    assert r1["latency_ms"]["p99"] >= r1["latency_ms"]["p50"]
