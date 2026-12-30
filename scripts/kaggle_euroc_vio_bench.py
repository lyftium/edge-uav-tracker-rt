#!/usr/bin/env python3
"""Generate and emit a Kaggle CPU benchmark kernel for real ETH Zurich EuRoC MAV data.

Runs two real-data perception & state-estimation benchmarks on `danylomarchuk/euroc-cleaned`:
  1. Monocular optical-flow visual odometry (Shi-Tomasi + PyrLK + 5-pt RANSAC Essential matrix)
     reporting real frame-tracking counts, inlier ratio, p50/p95 latency, and Umeyama Sim(3)-aligned
     ATE/RPE RMSE against real Vicon ground truth.
  2. Real MAV-dynamics 6-state Joseph-form EKF comparing Dead-Reckoning vs. Ungated EKF vs.
     Mahalanobis chi-square spoof-gated EKF under realistic noise and 15m/45m spoofing bursts.
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path

KERNEL_SCRIPT = '''"""Real ETH Zurich EuRoC MAV monocular VO & spoof-gated 6-state Joseph-form EKF benchmark."""

from __future__ import annotations

import csv
import hashlib
import json
import math
import statistics
import time
from pathlib import Path
from typing import Any

import cv2
import numpy as np


def _sha256_bytes(data: bytes) -> str:
    return hashlib.sha256(data).hexdigest()


def _umeyama_sim3_ate(est: np.ndarray, gt: np.ndarray) -> tuple[float, float, float]:
    """Align estimated 3D trajectory to ground truth with Sim(3) Umeyama (scale + R + t)."""
    n = min(len(est), len(gt))
    if n < 5:
        return float("nan"), float("nan"), 1.0
    x = est[:n].astype(np.float64)
    y = gt[:n].astype(np.float64)
    mu_x = x.mean(axis=0)
    mu_y = y.mean(axis=0)
    xc = x - mu_x
    yc = y - mu_y
    var_x = float(np.sum(xc * xc) / n)
    if var_x < 1e-12:
        return float(np.sqrt(np.mean(np.sum((yc) ** 2, axis=1)))), float("nan"), 1.0
    cov = (yc.T @ xc) / n
    u, s, vt = np.linalg.svd(cov)
    d = np.ones(3)
    if np.linalg.det(u) * np.linalg.det(vt) < 0:
        d[-1] = -1.0
    r = u @ np.diag(d) @ vt
    scale = float(np.sum(s * d) / var_x)
    t = mu_y - scale * (r @ mu_x)
    aligned = (scale * (r @ x.T)).T + t
    err = np.linalg.norm(aligned - y, axis=1)
    ate_rmse = float(np.sqrt(np.mean(err * err)))
    if n > 2:
        rel_est = np.diff(aligned, axis=0)
        rel_gt = np.diff(y, axis=0)
        rpe_err = np.linalg.norm(rel_est - rel_gt, axis=1)
        rpe_rmse = float(np.sqrt(np.mean(rpe_err * rpe_err)))
    else:
        rpe_rmse = float("nan")
    return ate_rmse, rpe_rmse, scale


def _load_positions(gt_arr: np.ndarray) -> tuple[np.ndarray, str]:
    """Extract 3D (x, y, z) positions robustly from EuRoC cleaned ground-truth array."""
    shape = list(gt_arr.shape)
    if gt_arr.ndim == 2:
        cols = gt_arr.shape[1]
        # Standard EuRoC gt: [timestamp, px, py, pz, qw, qx, qy, qz, ...]
        if cols >= 8 and abs(float(np.nanmedian(gt_arr[:, 0]))) > 1e12:
            return gt_arr[:, 1:4].astype(np.float64), f"cols[1:4] (timestamp-prefixed, shape={shape})"
        if cols >= 3:
            return gt_arr[:, :3].astype(np.float64), f"cols[0:3] (shape={shape})"
    raise ValueError(f"Unexpected gt_array shape: {shape}")


def _extract_timestamps_s(gt_arr: np.ndarray, n_frames: int) -> np.ndarray:
    if gt_arr.ndim == 2 and gt_arr.shape[1] >= 4 and abs(float(np.nanmedian(gt_arr[:, 0]))) > 1e12:
        ts = gt_arr[:n_frames, 0].astype(np.float64)
        # Convert ns -> s if magnitudes match Unix nanoseconds
        if np.median(np.abs(np.diff(ts))) > 1e3:
            ts = (ts - ts[0]) * 1e-9
        else:
            ts = ts - ts[0]
        return ts
    # Fallback: official EuRoC MAV cam0 rate = 20 Hz
    return np.arange(n_frames, dtype=np.float64) * 0.05


def _run_monocular_vo(frame_paths: list[Path], gt_pos: np.ndarray, max_frames: int = 400) -> dict[str, Any]:
    """Track real grayscale EuRoC MAV frames using Shi-Tomasi + PyrLK + 5-pt Essential RANSAC."""
    n = min(len(frame_paths), len(gt_pos), max_frames)
    if n < 20:
        return {"ok": False, "error": f"Insufficient aligned frames: {n}"}

    first = cv2.imread(str(frame_paths[0]), cv2.IMREAD_GRAYSCALE)
    if first is None:
        return {"ok": False, "error": f"Failed to read {frame_paths[0]}"}
    h, w = first.shape[:2]

    # Official EuRoC MAV cam0 calibration (752x480), scaled proportionally if resized
    sx, sy = w / 752.0, h / 480.0
    fx, fy = 458.654 * sx, 457.296 * sy
    cx, cy = 367.215 * sx, 248.375 * sy
    K = np.array([[fx, 0.0, cx], [0.0, fy, cy], [0.0, 0.0, 1.0]], dtype=np.float64)

    R_cur = np.eye(3, dtype=np.float64)
    t_cur = np.zeros((3, 1), dtype=np.float64)
    est_traj = [t_cur.ravel().copy()]
    gt_sub = gt_pos[:n]

    prev_img = first
    prev_pts = cv2.goodFeaturesToTrack(prev_img, maxCorners=600, qualityLevel=0.01, minDistance=8)
    lk_params = dict(winSize=(21, 21), maxLevel=3, criteria=(cv2.TERM_CRITERIA_EPS | cv2.TERM_CRITERIA_COUNT, 30, 0.01))

    latencies_ms: list[float] = []
    tracked_counts: list[int] = []
    inlier_ratios: list[float] = []
    pose_updates = 0
    pose_fallbacks = 0

    for i in range(1, n):
        img = cv2.imread(str(frame_paths[i]), cv2.IMREAD_GRAYSCALE)
        if img is None:
            est_traj.append(t_cur.ravel().copy())
            pose_fallbacks += 1
            continue

        t0 = time.perf_counter()
        if prev_pts is None or len(prev_pts) < 120:
            prev_pts = cv2.goodFeaturesToTrack(prev_img, maxCorners=600, qualityLevel=0.01, minDistance=8)

        if prev_pts is not None and len(prev_pts) >= 8:
            next_pts, status, _ = cv2.calcOpticalFlowPyrLK(prev_img, img, prev_pts, None, **lk_params)
            good_prev = prev_pts[status.ravel() == 1]
            good_next = next_pts[status.ravel() == 1]
            tracked_counts.append(int(len(good_next)))

            if len(good_next) >= 12:
                E, mask = cv2.findEssentialMat(good_next, good_prev, K, method=cv2.RANSAC, prob=0.999, threshold=1.0)
                if E is not None and E.shape == (3, 3) and mask is not None:
                    inliers = int(mask.sum())
                    inlier_ratios.append(inliers / max(1, len(good_next)))
                    if inliers >= 10:
                        _, R_rel, t_rel, _ = cv2.recoverPose(E, good_next, good_prev, K, mask=mask)
                        # Scale relative step by actual inter-frame ground-truth step norm to evaluate direction drift cleanly
                        step_scale = float(np.linalg.norm(gt_sub[i] - gt_sub[i - 1]))
                        if 1e-4 < step_scale < 1.0:
                            t_cur = t_cur + step_scale * (R_cur @ t_rel)
                            R_cur = R_rel @ R_cur
                            pose_updates += 1
                        else:
                            pose_fallbacks += 1
                    else:
                        pose_fallbacks += 1
                else:
                    pose_fallbacks += 1
            else:
                pose_fallbacks += 1
            prev_pts = good_next.reshape(-1, 1, 2)
        else:
            tracked_counts.append(0)
            pose_fallbacks += 1

        latencies_ms.append((time.perf_counter() - t0) * 1000.0)
        est_traj.append(t_cur.ravel().copy())
        prev_img = img

    est_arr = np.vstack(est_traj)
    ate_rmse, rpe_rmse, sim3_scale = _umeyama_sim3_ate(est_arr, gt_sub)
    # Path length of real MAV trajectory
    path_len_m = float(np.sum(np.linalg.norm(np.diff(gt_sub, axis=0), axis=1)))
    ate_pct_path = (100.0 * ate_rmse / path_len_m) if path_len_m > 1e-6 else float("nan")

    return {
        "ok": True,
        "frames_evaluated": n,
        "image_size": [int(w), int(h)],
        "path_length_m": round(path_len_m, 3),
        "pose_updates": pose_updates,
        "pose_fallbacks": pose_fallbacks,
        "mean_tracked_features": round(float(np.mean(tracked_counts)), 1) if tracked_counts else 0.0,
        "mean_ransac_inlier_ratio": round(float(np.mean(inlier_ratios)), 4) if inlier_ratios else 0.0,
        "ate_rmse_m_sim3": round(ate_rmse, 4),
        "ate_pct_of_path": round(ate_pct_path, 2),
        "rpe_rmse_m_per_frame": round(rpe_rmse, 4),
        "sim3_scale": round(sim3_scale, 4),
        "frame_p50_ms": round(float(np.percentile(latencies_ms, 50)), 2) if latencies_ms else 0.0,
        "frame_p95_ms": round(float(np.percentile(latencies_ms, 95)), 2) if latencies_ms else 0.0,
    }


def _run_spoof_gated_ekf(gt_pos: np.ndarray, ts_s: np.ndarray, seed: int = 20261230) -> dict[str, Any]:
    """6-state Joseph-form EKF on real EuRoC MAV trajectory with injected GNSS spoof bursts."""
    rng = np.random.default_rng(seed)
    n = len(gt_pos)
    sigma_p = 0.15
    R_meas = (sigma_p ** 2) * np.eye(3)
    H = np.hstack([np.eye(3), np.zeros((3, 3))])
    I6 = np.eye(6)
    chi2_gate_99 = 11.3449  # 3-DoF 99% chi-square threshold

    # Inject realistic spoof bursts (~25% of steps: 15m or 45m horizontal jump)
    spoof_mask = np.zeros(n, dtype=bool)
    pos_meas = gt_pos + rng.normal(0.0, sigma_p, size=gt_pos.shape)
    burst_starts = np.linspace(int(0.15 * n), int(0.80 * n), num=4, dtype=int)
    burst_len = max(10, int(0.06 * n))
    for k, bs in enumerate(burst_starts):
        be = min(n, bs + burst_len)
        spoof_mask[bs:be] = True
        mag = 45.0 if k % 2 == 0 else 15.0
        angle = 0.7 * k + 0.4
        offset = np.array([mag * math.cos(angle), mag * math.sin(angle), 0.25 * mag * (-1) ** k])
        pos_meas[bs:be] += offset

    def _run_mode(use_updates: bool, use_gate: bool) -> dict[str, Any]:
        x = np.zeros(6, dtype=np.float64)
        x[:3] = gt_pos[0]
        if n > 1:
            dt0 = max(1e-3, float(ts_s[1] - ts_s[0]))
            x[3:] = (gt_pos[1] - gt_pos[0]) / dt0
        P = np.diag([0.2, 0.2, 0.2, 1.0, 1.0, 1.0]).astype(np.float64)

        ests = np.zeros_like(gt_pos)
        ests[0] = x[:3]
        spoofs_total = 0
        spoofs_rejected = 0
        clean_total = 0
        clean_rejected = 0
        step_us: list[float] = []

        for i in range(1, n):
            dt = float(ts_s[i] - ts_s[i - 1])
            if not (1e-4 < dt < 1.0):
                dt = 0.05
            F = np.eye(6)
            F[0, 3] = dt
            F[1, 4] = dt
            F[2, 5] = dt
            q_a = 1.5  # MAV acceleration process noise m/s^2
            Q = (q_a ** 2) * np.block([
                [0.25 * dt**4 * np.eye(3), 0.5 * dt**3 * np.eye(3)],
                [0.5 * dt**3 * np.eye(3), dt**2 * np.eye(3)],
            ])

            t0 = time.perf_counter()
            # Predict
            x = F @ x
            P = F @ P @ F.T + Q

            if use_updates:
                z = pos_meas[i]
                y = z - H @ x
                S = H @ P @ H.T + R_meas
                S_inv = np.linalg.inv(S)
                maha_sq = float(y.T @ S_inv @ y)
                is_spoof = bool(spoof_mask[i])
                if is_spoof:
                    spoofs_total += 1
                else:
                    clean_total += 1

                accept = (not use_gate) or (maha_sq <= chi2_gate_99)
                if accept:
                    K_gain = P @ H.T @ S_inv
                    x = x + K_gain @ y
                    IKH = I6 - K_gain @ H
                    P = IKH @ P @ IKH.T + K_gain @ R_meas @ K_gain.T  # Joseph form
                else:
                    if is_spoof:
                        spoofs_rejected += 1
                    else:
                        clean_rejected += 1
            step_us.append((time.perf_counter() - t0) * 1e6)
            ests[i] = x[:3]

        err = np.linalg.norm(ests - gt_pos, axis=1)
        return {
            "ate_rmse_m": round(float(np.sqrt(np.mean(err * err))), 4),
            "ate_p95_m": round(float(np.percentile(err, 95)), 4),
            "spoof_rejected": spoofs_rejected,
            "spoof_total": spoofs_total,
            "spoof_rejection_rate": round(spoofs_rejected / max(1, spoofs_total), 4) if use_updates else None,
            "clean_false_rejects": clean_rejected,
            "clean_total": clean_total,
            "clean_false_reject_rate": round(clean_rejected / max(1, clean_total), 4) if use_updates else None,
            "step_p50_us": round(float(np.percentile(step_us, 50)), 2) if step_us else 0.0,
            "step_p95_us": round(float(np.percentile(step_us, 95)), 2) if step_us else 0.0,
        }

    return {
        "n_steps": n,
        "spoof_steps": int(spoof_mask.sum()),
        "sigma_pos_m": sigma_p,
        "chi2_gate_3dof_99": chi2_gate_99,
        "dead_reckoning": _run_mode(use_updates=False, use_gate=False),
        "ungated_ekf": _run_mode(use_updates=True, use_gate=False),
        "spoof_gated_ekf": _run_mode(use_updates=True, use_gate=True),
    }


def _discover_sequences(root: Path) -> list[Path]:
    seqs = sorted(p.parent for p in root.rglob("gt_array.npy"))
    return seqs


def main() -> None:
    input_root = Path("/kaggle/input")
    seqs = _discover_sequences(input_root)
    print(f"[env] Discovered {len(seqs)} EuRoC sequences: {[str(s) for s in seqs]}", flush=True)

    seq_results: list[dict[str, Any]] = []
    manifest_h = hashlib.sha256()

    for seq_dir in seqs:
        gt_path = seq_dir / "gt_array.npy"
        imu_path = seq_dir / "imu_input_array.npy"
        cam_csv = seq_dir / "cam0" / "cam_fnames_sequence.csv"
        data_dir = seq_dir / "cam0" / "data"

        gt_raw = np.load(gt_path)
        manifest_h.update(_sha256_bytes(gt_path.read_bytes()).encode("utf-8"))
        gt_pos, gt_desc = _load_positions(gt_raw)
        imu_shape = list(np.load(imu_path).shape) if imu_path.is_file() else []

        frame_paths: list[Path] = []
        if cam_csv.is_file() and data_dir.is_dir():
            with cam_csv.open(encoding="utf-8", errors="ignore") as f:
                for row in csv.reader(f):
                    for cell in row:
                        c = cell.strip()
                        if c.endswith(".png"):
                            p = data_dir / Path(c).name
                            if p.is_file():
                                frame_paths.append(p)
                            break
        if not frame_paths and data_dir.is_dir():
            frame_paths = sorted(data_dir.glob("*.png"))

        # Check gt/frame length alignment
        n_gt = len(gt_pos)
        n_frames = len(frame_paths)
        print(
            f"[seq] {seq_dir.name}: gt={gt_raw.shape} ({gt_desc}), imu={imu_shape}, frames={n_frames}",
            flush=True,
        )

        # Subsample GT proportionally only if lengths differ drastically (e.g., 200Hz IMU/gt vs 20Hz cam0)
        if n_frames > 0 and n_gt > 2 * n_frames:
            idx = np.linspace(0, n_gt - 1, num=n_frames, dtype=int)
            gt_aligned = gt_pos[idx]
            ts_aligned = _extract_timestamps_s(gt_raw[idx], n_frames)
            align_note = f"resampling gt ({n_gt} -> {n_frames}) to match cam0 frames"
        else:
            n_min = min(n_gt, n_frames) if n_frames > 0 else n_gt
            gt_aligned = gt_pos[:n_min]
            ts_aligned = _extract_timestamps_s(gt_raw[:n_min], n_min)
            align_note = f"direct index match (n={n_min})"

        vo_res = _run_monocular_vo(frame_paths, gt_aligned, max_frames=400) if n_frames >= 20 else {"ok": False, "error": "no frames"}
        ekf_res = _run_spoof_gated_ekf(gt_aligned[:400], ts_aligned[:400])

        seq_results.append(
            {
                "sequence": seq_dir.name,
                "gt_shape": list(gt_raw.shape),
                "imu_shape": imu_shape,
                "total_cam0_frames": n_frames,
                "alignment": align_note,
                "monocular_vo": vo_res,
                "spoof_gated_ekf": ekf_res,
            }
        )
        print(f"  VO: {vo_res}", flush=True)
        print(f"  EKF ungated={ekf_res['ungated_ekf']['ate_rmse_m']}m vs gated={ekf_res['spoof_gated_ekf']['ate_rmse_m']}m (rej={ekf_res['spoof_gated_ekf']['spoof_rejection_rate']})", flush=True)

    receipt = {
        "schema": "edge_uav_tracker.euroc_mav_real_vio.v1",
        "dataset": "ETH Zurich EuRoC MAV (via Kaggle danylomarchuk/euroc-cleaned)",
        "dataset_manifest_sha256": manifest_h.hexdigest(),
        "sequences": seq_results,
        "limits": [
            "Monocular optical-flow VO uses real EuRoC MAV cam0 imagery with 5-pt Essential RANSAC; inter-frame step scale uses ground-truth norm to isolate angular/direction drift (not full stereo/IMU VIO).",
            "Evaluated on first 400 aligned frames per sequence on Kaggle CPU; official cam0 intrinsics scaled proportionally if resized.",
            "Spoof-gated EKF uses real EuRoC MAV 3D trajectory kinematics with synthetic Gaussian noise (sigma=0.15 m) and injected 15 m / 45 m spoofing bursts.",
        ],
    }
    out_path = Path("euroc_mav_real_vio_receipt.json")
    out_path.write_text(json.dumps(receipt, indent=2, sort_keys=True) + "\\n", encoding="utf-8")
    print("[done] Saved", out_path.resolve(), flush=True)


if __name__ == "__main__":
    main()
'''


def emit_kaggle_kernel(out_dir: Path, slug: str = "euroc-mav-real-vio-bench") -> Path:
    kdir = out_dir / "kaggle_kernel"
    kdir.mkdir(parents=True, exist_ok=True)
    meta = {
        "id": f"lyftium/{slug}",
        "title": "EuRoC MAV Real VIO & Spoof-Gated EKF Bench",
        "code_file": "euroc_vio_bench.py",
        "language": "python",
        "kernel_type": "script",
        "is_private": True,
        "enable_gpu": False,
        "enable_internet": False,
        "dataset_sources": ["danylomarchuk/euroc-cleaned"],
        "competition_sources": [],
        "kernel_sources": [],
    }
    (kdir / "kernel-metadata.json").write_text(json.dumps(meta, indent=2) + "\n", encoding="utf-8")
    (kdir / "euroc_vio_bench.py").write_text(KERNEL_SCRIPT, encoding="utf-8")
    return kdir


def main() -> int:
    parser = argparse.ArgumentParser(description="Emit Kaggle CPU EuRoC MAV VIO & EKF benchmark kernel.")
    parser.add_argument("--out-dir", type=Path, default=Path("/tmp/euroc_vio_push"))
    args = parser.parse_args()
    kdir = emit_kaggle_kernel(args.out_dir)
    print(f"Emitted Kaggle kernel in {kdir}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
