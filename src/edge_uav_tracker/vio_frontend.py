"""Pure-Python VIO front-end primitives: camera calibration, RANSAC motion estimation,
and optical obstruction detection (stdlib only, zero third-party dependencies).
"""

from __future__ import annotations

import json
import math
import random
import time
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Sequence


@dataclass(frozen=True)
class CameraIntrinsics:
    """Pinhole camera intrinsics with Brown-Conrady radial/tangential distortion."""

    fx: float
    fy: float
    cx: float
    cy: float
    k1: float = 0.0
    k2: float = 0.0
    p1: float = 0.0
    p2: float = 0.0
    k3: float = 0.0

    @classmethod
    def from_kitti_calib(cls, text: str, *, key: str = "P2") -> "CameraIntrinsics":
        """Parse a KITTI projection matrix row (default ``P2:``) into intrinsics."""
        prefix = f"{key}:"
        for raw_line in text.splitlines():
            line = raw_line.strip()
            if not line.startswith(prefix):
                continue
            parts = line[len(prefix) :].strip().split()
            if len(parts) != 12:
                raise ValueError(f"Expected 12 floats for {prefix}, got {len(parts)}")
            vals = [float(p) for p in parts]
            fx, cx, fy, cy = vals[0], vals[2], vals[5], vals[6]
            if fx <= 0.0 or fy <= 0.0:
                raise ValueError("Focal lengths must be positive.")
            return cls(fx=fx, fy=fy, cx=cx, cy=cy)
        raise ValueError(f"Calibration entry {prefix} not found.")

    def project_point(self, x: float, y: float, z: float) -> tuple[float, float]:
        """Project a 3D camera-frame point ``(x, y, z)`` to distorted pixel ``(u, v)``."""
        if z <= 0.0:
            raise ValueError("Depth z must be positive.")
        xn = x / z
        yn = y / z
        r2 = xn * xn + yn * yn
        r4 = r2 * r2
        r6 = r4 * r2
        radial = 1.0 + self.k1 * r2 + self.k2 * r4 + self.k3 * r6
        dx = 2.0 * self.p1 * xn * yn + self.p2 * (r2 + 2.0 * xn * xn)
        dy = self.p1 * (r2 + 2.0 * yn * yn) + 2.0 * self.p2 * xn * yn
        xd = xn * radial + dx
        yd = yn * radial + dy
        return (self.fx * xd + self.cx, self.fy * yd + self.cy)

    def undistort_point(
        self,
        u: float,
        v: float,
        *,
        max_iter: int = 12,
        tol: float = 1e-9,
    ) -> tuple[float, float]:
        """Iteratively undistort pixel ``(u, v)`` to normalized plane ``(xn, yn)``."""
        xd = (u - self.cx) / self.fx
        yd = (v - self.cy) / self.fy
        xn, yn = xd, yd
        for _ in range(max_iter):
            r2 = xn * xn + yn * yn
            r4 = r2 * r2
            r6 = r4 * r2
            radial = 1.0 + self.k1 * r2 + self.k2 * r4 + self.k3 * r6
            if abs(radial) < 1e-9:
                break
            dx = 2.0 * self.p1 * xn * yn + self.p2 * (r2 + 2.0 * xn * xn)
            dy = self.p1 * (r2 + 2.0 * yn * yn) + 2.0 * self.p2 * xn * yn
            xn_next = (xd - dx) / radial
            yn_next = (yd - dy) / radial
            if math.hypot(xn_next - xn, yn_next - yn) < tol:
                xn, yn = xn_next, yn_next
                break
            xn, yn = xn_next, yn_next
        return (xn, yn)


def _fit_similarity_2pt(
    p1: tuple[float, float],
    p2: tuple[float, float],
    q1: tuple[float, float],
    q2: tuple[float, float],
) -> tuple[float, float, float, float] | None:
    dpx, dpy = p2[0] - p1[0], p2[1] - p1[1]
    denom = dpx * dpx + dpy * dpy
    if denom < 1e-6:
        return None
    dqx, dqy = q2[0] - q1[0], q2[1] - q1[1]
    a = (dpx * dqx + dpy * dqy) / denom
    b = (dpx * dqy - dpy * dqx) / denom
    tx = q1[0] - (a * p1[0] - b * p1[1])
    ty = q1[1] - (b * p1[0] + a * p1[1])
    return (a, b, tx, ty)


def _refit_similarity_lsq(
    pts_prev: Sequence[tuple[float, float]],
    pts_curr: Sequence[tuple[float, float]],
    indices: Sequence[int],
) -> tuple[float, float, float, float]:
    n = len(indices)
    if n < 2:
        return (1.0, 0.0, 0.0, 0.0)
    mx = sum(pts_prev[i][0] for i in indices) / n
    my = sum(pts_prev[i][1] for i in indices) / n
    nx = sum(pts_curr[i][0] for i in indices) / n
    ny = sum(pts_curr[i][1] for i in indices) / n
    denom = 0.0
    num_a = 0.0
    num_b = 0.0
    for i in indices:
        px, py = pts_prev[i][0] - mx, pts_prev[i][1] - my
        qx, qy = pts_curr[i][0] - nx, pts_curr[i][1] - ny
        denom += px * px + py * py
        num_a += px * qx + py * qy
        num_b += px * qy - py * qx
    if denom < 1e-9:
        return (1.0, 0.0, nx - mx, ny - my)
    a = num_a / denom
    b = num_b / denom
    tx = nx - (a * mx - b * my)
    ty = ny - (b * mx + a * my)
    return (a, b, tx, ty)


def ransac_translation_homography(
    pts_prev: Sequence[tuple[float, float]],
    pts_curr: Sequence[tuple[float, float]],
    *,
    threshold_px: float = 2.0,
    iterations: int = 120,
    seed: int = 42,
) -> dict[str, Any]:
    """Deterministic seeded RANSAC estimating 2D similarity motion between frames."""
    n = len(pts_prev)
    if n != len(pts_curr):
        raise ValueError("Correspondence lists must have equal length.")
    if n < 2:
        raise ValueError("At least 2 correspondences are required.")

    rng = random.Random(seed)
    thresh2 = threshold_px * threshold_px
    best_inliers: list[int] = []
    best_sse = float("inf")
    best_model: tuple[float, float, float, float] = (1.0, 0.0, 0.0, 0.0)

    for _ in range(iterations):
        i, j = rng.sample(range(n), 2)
        model = _fit_similarity_2pt(pts_prev[i], pts_prev[j], pts_curr[i], pts_curr[j])
        if model is None:
            continue
        a, b, tx, ty = model
        inliers: list[int] = []
        sse = 0.0
        for idx in range(n):
            px, py = pts_prev[idx]
            ex = a * px - b * py + tx - pts_curr[idx][0]
            ey = b * px + a * py + ty - pts_curr[idx][1]
            err2 = ex * ex + ey * ey
            if err2 <= thresh2:
                inliers.append(idx)
                sse += err2
        if len(inliers) > len(best_inliers) or (
            len(inliers) == len(best_inliers) and sse < best_sse
        ):
            best_inliers = inliers
            best_sse = sse
            best_model = model

    if len(best_inliers) >= 2:
        best_model = _refit_similarity_lsq(pts_prev, pts_curr, best_inliers)
        a, b, tx, ty = best_model
        refined: list[int] = []
        sse = 0.0
        for idx in range(n):
            px, py = pts_prev[idx]
            ex = a * px - b * py + tx - pts_curr[idx][0]
            ey = b * px + a * py + ty - pts_curr[idx][1]
            err2 = ex * ex + ey * ey
            if err2 <= thresh2:
                refined.append(idx)
                sse += err2
        best_inliers = refined
        best_sse = sse

    a, b, tx, ty = best_model
    inlier_set = set(best_inliers)
    inlier_count = len(best_inliers)
    rmse = math.sqrt(best_sse / inlier_count) if inlier_count else float("inf")
    return {
        "inlier_mask": [idx in inlier_set for idx in range(n)],
        "inlier_count": inlier_count,
        "inlier_ratio": inlier_count / n,
        "rmse_px": rmse,
        "dx": tx,
        "dy": ty,
        "dtheta_rad": math.atan2(b, a),
        "scale": math.hypot(a, b),
    }


def _std(values: Sequence[float]) -> float:
    if not values:
        return 0.0
    mean = sum(values) / len(values)
    var = sum((v - mean) * (v - mean) for v in values) / len(values)
    return math.sqrt(var)


def detect_optical_obstruction(
    grid: Sequence[Sequence[float]],
    *,
    dark_threshold: float = 18.0,
    dark_ratio_max: float = 0.65,
    sat_threshold: float = 245.0,
    sat_ratio_max: float = 0.55,
    blur_var_min: float = 35.0,
    quadrant_ratio_min: float = 0.18,
) -> dict[str, Any]:
    """Classify a grayscale frame grid (0..255) for lens obstruction, glare, or defocus."""
    h = len(grid)
    if h < 4:
        raise ValueError("Grid height must be >= 4.")
    w = len(grid[0])
    if w < 4 or any(len(row) != w for row in grid):
        raise ValueError("Grid must be rectangular with width >= 4.")

    total = h * w
    dark = 0
    sat = 0
    for row in grid:
        for val in row:
            if val <= dark_threshold:
                dark += 1
            if val >= sat_threshold:
                sat += 1
    dark_ratio = dark / total
    sat_ratio = sat / total

    # 2D discrete Laplacian variance (defocus / motion-blur proxy)
    lap_vals: list[float] = []
    for y in range(1, h - 1):
        row_u = grid[y - 1]
        row_c = grid[y]
        row_d = grid[y + 1]
        for x in range(1, w - 1):
            lap_vals.append(4.0 * row_c[x] - row_u[x] - row_d[x] - row_c[x - 1] - row_c[x + 1])
    lap_std = _std(lap_vals)
    lap_var = lap_std * lap_std

    # 2x2 quadrant contrast balance (partial lens occlusion)
    mid_y, mid_x = h // 2, w // 2
    quad_stds: list[float] = []
    for y0, y1 in ((0, mid_y), (mid_y, h)):
        for x0, x1 in ((0, mid_x), (mid_x, w)):
            vals = [grid[y][x] for y in range(y0, y1) for x in range(x0, x1)]
            quad_stds.append(_std(vals))
    max_q = max(quad_stds)
    min_q_ratio = (min(quad_stds) / max_q) if max_q > 1e-6 else 1.0

    if dark_ratio >= dark_ratio_max:
        state = "OCCLUDED"
    elif sat_ratio >= sat_ratio_max:
        state = "SATURATED"
    elif min_q_ratio < quadrant_ratio_min and max_q >= 15.0:
        state = "OCCLUDED"
    elif lap_var < blur_var_min:
        state = "BLURRED"
    else:
        state = "CLEAR"

    return {
        "state": state,
        "laplacian_var": round(lap_var, 4),
        "dark_ratio": round(dark_ratio, 4),
        "sat_ratio": round(sat_ratio, 4),
        "min_quadrant_std_ratio": round(min_q_ratio, 4),
        "obstructed": state != "CLEAR",
    }


def _percentile(sorted_vals: Sequence[float], pct: float) -> float:
    if not sorted_vals:
        return 0.0
    pos = (len(sorted_vals) - 1) * (pct / 100.0)
    lo = int(math.floor(pos))
    hi = min(len(sorted_vals) - 1, lo + 1)
    frac = pos - lo
    return sorted_vals[lo] + (sorted_vals[hi] - sorted_vals[lo]) * frac


def _make_textured_grid(w: int, h: int, rng: random.Random) -> list[list[float]]:
    out: list[list[float]] = []
    for y in range(h):
        row: list[float] = []
        for x in range(w):
            checker = 175.0 if ((x // 2) + (y // 2)) % 2 == 0 else 75.0
            row.append(max(0.0, min(255.0, checker + rng.gauss(0.0, 10.0))))
        out.append(row)
    return out


def _box_blur(grid: list[list[float]], passes: int = 3) -> list[list[float]]:
    cur = grid
    h, w = len(cur), len(cur[0])
    for _ in range(passes):
        nxt = [[0.0] * w for _ in range(h)]
        for y in range(h):
            for x in range(w):
                acc = 0.0
                cnt = 0
                for dy in (-1, 0, 1):
                    yy = y + dy
                    if 0 <= yy < h:
                        for dx in (-1, 0, 1):
                            xx = x + dx
                            if 0 <= xx < w:
                                acc += cur[yy][xx]
                                cnt += 1
                nxt[y][x] = acc / cnt
        cur = nxt
    return cur


def run_vio_frontend_benchmark(seed: int = 2026) -> dict[str, Any]:
    """Run deterministic VIO front-end, calibration, and obstruction benchmark."""
    rng = random.Random(seed)
    frame_latencies_ms: list[float] = []

    # 1. Brown-Conrady projection + undistortion round-trip (100 3D points)
    cam_dist = CameraIntrinsics(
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
    errs_px: list[float] = []
    for _ in range(100):
        x = rng.uniform(-6.0, 6.0)
        y = rng.uniform(-2.2, 2.2)
        z = rng.uniform(8.0, 35.0)
        u, v = cam_dist.project_point(x, y, z)
        xn, yn = cam_dist.undistort_point(u, v)
        errs_px.append(math.hypot(xn * cam_dist.fx - (x / z) * cam_dist.fx, yn * cam_dist.fy - (y / z) * cam_dist.fy))
    calib_rmse = math.sqrt(sum(e * e for e in errs_px) / len(errs_px))
    calib_max = max(errs_px)

    # 2. KITTI-0000 calib.txt intrinsic parse verification
    calib_path = Path(__file__).resolve().parent / "data" / "kitti-0000" / "calib.txt"
    kitti_cam = CameraIntrinsics.from_kitti_calib(calib_path.read_text(encoding="utf-8"))

    # 3. Seeded RANSAC across 40 synthetic frames with 40% dynamic outliers
    tp = fp = fn = 0
    inlier_rmses: list[float] = []
    for f_idx in range(40):
        true_theta = rng.uniform(-0.08, 0.08)
        true_dx = rng.uniform(-12.0, 12.0)
        true_dy = rng.uniform(-8.0, 8.0)
        true_scale = rng.uniform(0.96, 1.04)
        ca, sa = math.cos(true_theta) * true_scale, math.sin(true_theta) * true_scale
        pts_prev: list[tuple[float, float]] = []
        pts_curr: list[tuple[float, float]] = []
        is_inlier_gt: list[bool] = []
        for _ in range(30):
            px, py = rng.uniform(40.0, 1100.0), rng.uniform(40.0, 600.0)
            qx = ca * px - sa * py + true_dx + rng.gauss(0.0, 0.45)
            qy = sa * px + ca * py + true_dy + rng.gauss(0.0, 0.45)
            pts_prev.append((px, py))
            pts_curr.append((qx, qy))
            is_inlier_gt.append(True)
        for _ in range(20):  # 40% outliers
            px, py = rng.uniform(40.0, 1100.0), rng.uniform(40.0, 600.0)
            qx = px + rng.uniform(-140.0, 140.0)
            qy = py + rng.uniform(-140.0, 140.0)
            pts_prev.append((px, py))
            pts_curr.append((qx, qy))
            is_inlier_gt.append(False)

        t0 = time.perf_counter()
        res = ransac_translation_homography(
            pts_prev, pts_curr, threshold_px=2.0, iterations=120, seed=seed + f_idx
        )
        frame_latencies_ms.append((time.perf_counter() - t0) * 1000.0)
        inlier_rmses.append(res["rmse_px"])
        for pred, gt in zip(res["inlier_mask"], is_inlier_gt):
            if pred and gt:
                tp += 1
            elif pred and not gt:
                fp += 1
            elif not pred and gt:
                fn += 1

    prec = tp / (tp + fp) if (tp + fp) else 0.0
    rec = tp / (tp + fn) if (tp + fn) else 0.0
    f1 = (2.0 * prec * rec / (prec + rec)) if (prec + rec) else 0.0

    # 4. Optical obstruction detection across 40 synthetic grayscale grids (24x24)
    cases: list[tuple[str, list[list[float]]]] = []
    for _ in range(10):
        cases.append(("CLEAR", _make_textured_grid(24, 24, rng)))
    for i in range(10):
        g = _make_textured_grid(24, 24, rng)
        if i < 5:
            # Full/heavy dark lens cover
            for y in range(24):
                for x in range(24):
                    if rng.random() < 0.85:
                        g[y][x] = rng.uniform(0.0, 12.0)
        else:
            # Partial corner obstruction (top-left quadrant blocked)
            for y in range(12):
                for x in range(12):
                    g[y][x] = rng.uniform(4.0, 10.0)
        cases.append(("OCCLUDED", g))
    for _ in range(10):
        cases.append(("BLURRED", _box_blur(_make_textured_grid(24, 24, rng), passes=4)))
    for _ in range(10):
        g = [[rng.uniform(246.0, 255.0) if rng.random() < 0.8 else rng.uniform(190.0, 240.0) for _ in range(24)] for _ in range(24)]
        cases.append(("SATURATED", g))

    correct = 0
    obs_fn = 0
    for expected, grid in cases:
        t0 = time.perf_counter()
        out = detect_optical_obstruction(grid)
        frame_latencies_ms.append((time.perf_counter() - t0) * 1000.0)
        if out["state"] == expected:
            correct += 1
        if expected != "CLEAR" and not out["obstructed"]:
            obs_fn += 1

    lats = sorted(frame_latencies_ms)
    return {
        "schema": "edge_uav_tracker.vio_frontend_receipt.v1",
        "seed": seed,
        "synthetic": True,
        "calibration": {
            "n_points": len(errs_px),
            "roundtrip_rmse_px": round(calib_rmse, 8),
            "roundtrip_max_px": round(calib_max, 8),
            "kitti_p2": {
                "fx": kitti_cam.fx,
                "fy": kitti_cam.fy,
                "cx": kitti_cam.cx,
                "cy": kitti_cam.cy,
            },
        },
        "ransac": {
            "n_frames": 40,
            "outlier_fraction": 0.4,
            "threshold_px": 2.0,
            "iterations": 120,
            "precision": round(prec, 4),
            "recall": round(rec, 4),
            "f1": round(f1, 4),
            "mean_inlier_rmse_px": round(sum(inlier_rmses) / len(inlier_rmses), 4),
        },
        "obstruction": {
            "n_frames": len(cases),
            "grid_size": "24x24",
            "accuracy": round(correct / len(cases), 4),
            "correct": correct,
            "false_negatives": obs_fn,
        },
        "latency_ms": {
            "n_calls": len(lats),
            "p50": round(_percentile(lats, 50.0), 4),
            "p95": round(_percentile(lats, 95.0), 4),
            "p99": round(_percentile(lats, 99.0), 4),
        },
    }


def main() -> None:
    import argparse

    parser = argparse.ArgumentParser(description="Run synthetic VIO front-end benchmark.")
    parser.add_argument("--out", type=Path, default=None)
    parser.add_argument("--seed", type=int, default=2026)
    args = parser.parse_args()
    receipt = run_vio_frontend_benchmark(seed=args.seed)
    rendered = json.dumps(receipt, indent=2) + "\n"
    if args.out is not None:
        args.out.parent.mkdir(parents=True, exist_ok=True)
        args.out.write_text(rendered, encoding="utf-8")
    print(rendered, end="")


if __name__ == "__main__":
    main()
