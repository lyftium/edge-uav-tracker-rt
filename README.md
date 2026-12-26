# edge-uav-tracker-rt

Deterministic, zero-dependency real-time multi-object perception and tracking benchmark for degraded synthetic aerial streams (sensor noise, occlusions, clutter).

## What it demonstrates

- **Reproducible synthetic aerial simulator** (`simulator.py`): coordinated-turn 2D targets with Gaussian measurement noise, stochastic dropouts, multi-frame occlusions, and Poisson false-alarm clutter.
- **Constant-velocity 2D Kalman filter** (`kalman.py`): closed-form 2×2 covariance updates per axis + Mahalanobis innovation gating + IoU overlap.
- **Exact Kuhn-Munkres (Hungarian) linear assignment** (`hungarian.py`): pure-Python \(O(n^3)\) optimal bipartite matcher with two-stage high/low-confidence association (`tracker.py`).
- **CLEAR MOT & global IDF1 evaluation** (`metrics.py`): MOTA, MOTP, ID switches, and exact global bipartite IDF1.
- **Latency budget & CI regression gate** (`benchmark.py`, `.github/workflows/ci.yml`): per-frame p50/p95/p99 latency enforcement + MOTA/IDF1 floors.

## Quick start

```bash
pip install -e . pytest
pytest -q
python -m edge_uav_tracker.benchmark --out results/bench_receipt.json
```

All scenarios and receipts are 100% synthetic and CPU-only (no external datasets, weights, or API keys).
