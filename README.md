# Drone Tracking Studio

An interactive application that follows multiple objects in aerial scenes and keeps their identities through occlusions and crossing paths. Compare two tracking methods side by side, draw an area to monitor, and inspect individual objects.

```bash
pip install -e .
drone-tracking-studio serve
```

Open `http://127.0.0.1:8766`. Python 3.11 or later is required; the application has no third-party runtime dependencies.

- **Explore difficult scenes:** change the number of objects, missed detections, and false detections.
- **Compare tracking methods:** run motion-only and appearance-assisted tracking on exactly the same detections.
- **Monitor an area:** draw a rectangle to see current occupancy and entries, or click an object to inspect its track.
- **Bring your own data:** import detections from another detector and overlay the resulting tracks on a local video.
- **Share the result:** export tracks as CSV or save a standalone HTML demo that works offline.

```bash
drone-tracking-studio export --out drone-tracking-demo.html
drone-tracking-studio sample --out sample-detections.json
drone-tracking-studio export --input sample-detections.json --out custom-demo.html
```

## 3D tracking with sensor fusion

The 3D replay connects this tracker to the six-state filter from `edge-sensor-fusion-ekf`. It estimates the observer's position from inertial and GNSS data, transforms camera and range measurements into world coordinates, and associates anonymous measurements with 3D tracks.

```bash
drone-tracking-3d export --out tracking-3d.html
drone-tracking-3d site --out static-site
```

Open `static-site/index.html` directly or copy the directory to any static web host, including a subdirectory of GitHub Pages. All links are relative and no server-side application is needed. The site contains the 3D fusion replay, Drone Tracking Studio and Flight Navigation Explorer.

The default replay uses all 154 frames of the public [KITTI tracking sequence 0000](https://www.cvlibs.net/datasets/kitti/eval_tracking.php), recorded by a road vehicle. It includes the original annotations, calibration and GPS/IMU data. Camera and range measurements are **simulated from those annotations**; monocular depth assumes known object height. A separate synthetic aerial scene is also included. The viewer compares three methods and lets you replay a camera interruption or range and GNSS faults.

```bash
# Convert another downloaded KITTI sequence, inspect or edit the JSON, then replay it.
drone-tracking-3d convert --kitti /path/to/training --sequence 0003 --out recording.json
drone-tracking-3d export --input recording.json --out custom-3d.html
```

The JSON contains camera calibration and synchronized observer poses. Each observer pose describes the camera in world coordinates, with a camera-to-world rotation matrix. To replay external measurements, add `camera` and `range` lists to every frame. Camera entries contain `u`, `v` and estimated `depth`; range entries are `[x, y, z]` points in camera coordinates. Reference annotations are optional in that case and are used only for evaluation.

The KITTI data in `src/edge_uav_tracker/data/kitti-0000/` is distributed separately from the MIT-licensed code, under CC BY-NC-SA 3.0. See that directory's `NOTICE.txt`.

## Import format

```json
{
  "width": 1280,
  "height": 720,
  "fps": 20,
  "frames": [
    {
      "detections": [
        {"bbox": [100, 120, 140, 150], "score": 0.92}
      ]
    },
    {
      "detections": [
        {"bbox": [105, 120, 145, 150], "score": 0.90}
      ]
    }
  ]
}
```

Bounding boxes are pixel coordinates `[x1, y1, x2, y2]`. Each detection can include an optional 16-dimensional `embedding`; without embeddings, both views use motion only. To calculate accuracy metrics, add a `ground_truth` list to every frame, with objects containing an `id` and a `bbox`. Otherwise, accuracy metrics are shown as unavailable. Imports support up to 300 frames and 80 detections per frame.

The studio tracks existing detections; it does not detect objects in raw video. Attached videos remain in the browser and are not included in exported files. Use a constant-frame-rate video whose first frame matches the first detection frame.

## Recorded sequences in MOTChallenge format

The studio can replay recorded detector output in the standard [MOTChallenge format](https://motchallenge.net/instructions/). Import `seqinfo.ini` and `det/det.txt` in the browser, optionally adding `gt/gt.txt` to measure tracking accuracy.

```bash
drone-tracking-studio export --mot /path/to/sequence --start-frame 1 --max-frames 300 --out recorded-demo.html
```

Each file uses comma-separated rows beginning with `frame,id,left,top,width,height,confidence`. Frames are numbered from 1. The importer preserves empty frames, clips boxes to the image, and ignores annotations marked as inactive. If a frame contains more than 80 detections, it keeps the 80 with the highest confidence. The studio reports these adjustments.

For detections whose confidence is `-1`, provide an explicit replacement, for example `--unscored-confidence 0.9`. Use **MOTChallenge tracks** to export the appearance-assisted tracks with the original frame numbers. When attaching a video, start it at the first imported frame. The MOTChallenge importer does not download or redistribute MOTChallenge data.

## Tracking engine


Deterministic, zero-dependency real-time multi-object perception and tracking benchmark for degraded synthetic aerial streams (sensor noise, occlusions, clutter, crossing trajectories, and appearance Re-ID).

## What it demonstrates

- **Reproducible synthetic aerial simulator** (`simulator.py`): coordinated-turn 2D targets + opposing crossing pairs with Gaussian measurement noise, stochastic dropouts, multi-frame occlusions, Poisson false-alarm clutter, and noisy 16-D unit appearance descriptors.
- **Constant-velocity 2D Kalman filter** (`kalman.py`): closed-form 2×2 covariance updates per axis + Mahalanobis innovation gating + IoU overlap.
- **Exact Kuhn-Munkres (Hungarian) linear assignment** (`hungarian.py`): pure-Python \(O(n^3)\) optimal bipartite matcher with two-stage high/low-confidence association + **EMA appearance Re-ID cosine-distance gating** (`tracker.py`).
- **CLEAR MOT, global IDF1 & Re-ID ablation** (`metrics.py`, `benchmark.py`): MOTA, MOTP, ID switches, exact global bipartite IDF1, and paired Motion-only vs. Motion+Re-ID ablation on identical seeds.
- **Native Rust real-time core** (`rust/src/main.rs`): zero-crate `std`-only Rust implementation of the 2D Kalman + exact Hungarian solver, exercised by a separate motion-only microbenchmark.
- **Latency budget & CI regression gate** (`.github/workflows/ci.yml`): per-frame p50/p95/p99 latency enforcement + MOTA/IDF1 floors + Rust `cargo test --release`.

## Measured results

Synthetic benchmark, 120 frames per scenario, Python 3.13.5 on x86_64 CPU. Raw data: [Python receipt](results/bench_receipt.json) and [Rust receipt](results/rust_bench_receipt.json).

| Scenario | Seed | MOTA | IDF1 | ID switches | p95 (ms) | p99 (ms) |
|---|---:|---:|---:|---:|---:|---:|
| `nominal_patrol` | 42 | 0.9365 | 0.9673 | 0 | 0.189 | 0.240 |
| `degraded_clutter_occlusion` | 1337 | 0.8292 | 0.8809 | 4 | 0.326 | 0.383 |
| `crossing_reid_stress` | 31415 | 0.8600 | 0.9255 | 0 | 0.205 | 0.246 |
| `dense_swarm_stress` | 2026 | 0.9062 | 0.9229 | 2 | 0.415 | 0.449 |

Across the four scenarios, enabling appearance Re-ID changed mean IDF1 from 0.9011 to 0.9242 and reduced ID switches from 23 to 6.

The separate Rust microbenchmark (16 targets, 200 frames, motion only) measured p50 3.40 µs, p95 4.31 µs and p99 4.96 µs. It uses a simpler workload than the Python benchmark, so the two latencies are not a direct speed comparison.

### Limitations

All trajectories, detections and appearance descriptors are synthetic. The Rust implementation is a standalone microbenchmark and does not include the Python tracker's full lifecycle or Re-ID logic. No measurements were taken on an embedded device.

## VIO Front-End, Camera Calibration & Obstruction Detection

`src/edge_uav_tracker/vio_frontend.py` adds pure-Python, zero-dependency front-end primitives complementary to the 2D/3D tracker:

- **Camera intrinsics & Brown-Conrady distortion** (`CameraIntrinsics`): parses KITTI `calib.txt` `P2:` intrinsics, projects 3D points with radial/tangential distortion (`k1, k2, p1, p2, k3`), and iteratively undistorts pixels back to the normalized image plane.
- **Seeded RANSAC 2D similarity motion** (`ransac_translation_homography`): rejects dynamic clutter outliers from 2-point minimal samples between consecutive frames with least-squares inlier refitting.
- **Optical obstruction detector** (`detect_optical_obstruction`): classifies grayscale frames as `CLEAR`, `OCCLUDED` (full dark cover or 2×2 quadrant contrast collapse), `BLURRED` (discrete 2D Laplacian variance), or `SATURATED` (glare).

Synthetic benchmark receipt ([`results/vio_frontend_receipt.json`](results/vio_frontend_receipt.json), `seed=2026`, Python 3.11 stdlib):

| Check | Measured result | Scope / limit |
|---|---|---|
| Brown-Conrady round-trip (`n=100` 3D pts) | RMSE `2.5e-7 px`, max `2.54e-6 px` | Known distortion model, no calibration noise |
| KITTI-0000 `P2:` intrinsic parse | `fx=fy=721.5377`, `cx=609.5593`, `cy=172.854` | Matches bundled `src/edge_uav_tracker/data/kitti-0000/calib.txt` |
| Seeded RANSAC (`40` frames, `40%` outliers) | Precision `0.9992`, recall `1.0`, F1 `0.9996`, RMSE `0.6165 px` | Synthetic 2D correspondences, not raw image keypoints |
| Obstruction detection (`40` frames, `24×24`) | Accuracy `40/40` (`1.0`), `0` false negatives | Synthetic grayscale grids, not flight-recorded lens fouling |
| Per-call latency (`n=80` calls, CPU) | p50 `0.669 ms`, p95 `1.3282 ms`, p99 `1.6746 ms` | Single-threaded Python benchmark, not embedded flight hardware |

```bash
python -m edge_uav_tracker.vio_frontend --out results/vio_frontend_receipt.json
```

Native zero-crate Rust (`#![forbid(unsafe_code)]`, `rust/src/main.rs`) runs the Brown-Conrady undistortion (100 points) and 24×24 optical obstruction check (40 synthetic frames) in the same standalone microbenchmark ([`results/rust_vio_receipt.json`](results/rust_vio_receipt.json), `cargo run --release`):

- Undistortion round-trip: RMSE `0.00000008 px` (`8e-8 px`), max `0.00000078 px` (`7.8e-7 px`), `n=100` points.
- Obstruction detection (`24×24`, 40 synthetic frames): TP `30`, FP `0`, FN `0`, TN `10`.
- Per-iteration latency (100 undistortions + 1 obstruction check, CPU): p50 `9.88 µs`, p95 `14.88 µs`, p99 `44.58 µs` (synthetic CPU microbenchmark; not flight hardware).
- Motion-only tracker core in the same run (`16` targets, `200` frames): p50 `4.21 µs`, p95 `12.67 µs`, p99 `199.17 µs`.

## Quick start

```bash
pip install -e . pytest
pytest -q
python -m edge_uav_tracker.benchmark --out results/bench_receipt.json

cd rust && cargo test --release && cargo run --release
```

All scenarios and receipts are 100% synthetic and CPU-only (no external datasets, weights, or API keys).
