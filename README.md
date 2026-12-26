# edge-uav-tracker-rt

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

## Quick start

```bash
pip install -e . pytest
pytest -q
python -m edge_uav_tracker.benchmark --out results/bench_receipt.json

cd rust && cargo test --release && cargo run --release
```

All scenarios and receipts are 100% synthetic and CPU-only (no external datasets, weights, or API keys).
