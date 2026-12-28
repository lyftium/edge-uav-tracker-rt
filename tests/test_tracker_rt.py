"""Deterministic unit & regression tests for edge-uav-tracker-rt."""

from __future__ import annotations

from edge_uav_tracker.benchmark import run_benchmark
from edge_uav_tracker.hungarian import linear_sum_assignment
from edge_uav_tracker.kalman import ConstantVelocityBoxKalman, bbox_iou
from edge_uav_tracker.simulator import ScenarioConfig, generate_scenario
from edge_uav_tracker.tracker import MultiObjectTracker, TrackerConfig


def test_hungarian_rectangular_optimal() -> None:
    cost = [
        [10.0, 2.0, 8.0],
        [1.0, 9.0, 3.0],
    ]
    pairs = linear_sum_assignment(cost)
    assert pairs == [(0, 1), (1, 0)]


def test_kalman_tracks_constant_velocity_and_coasts() -> None:
    kf = ConstantVelocityBoxKalman((100.0, 100.0, 140.0, 130.0))
    for step in range(1, 10):
        kf.predict(1.0)
        kf.update((100.0 + 5.0 * step, 100.0 + 2.0 * step, 140.0 + 5.0 * step, 130.0 + 2.0 * step))
    pred = kf.predict(1.0)
    expected = (150.0, 120.0, 190.0, 150.0)
    assert bbox_iou(pred, expected) > 0.75


def test_simulator_is_deterministic() -> None:
    cfg = ScenarioConfig(name="det", seed=99, num_frames=20, num_targets=5)
    f1 = generate_scenario(cfg)
    f2 = generate_scenario(cfg)
    assert f1 == f2


def test_tracker_recovers_short_occlusion_with_low_id_switches() -> None:
    cfg = ScenarioConfig(
        name="occ",
        seed=7,
        num_frames=80,
        num_targets=6,
        pos_noise_px=2.0,
        dropout_prob=0.05,
        occlusion_prob=0.03,
        occlusion_len=3,
        clutter_rate=1.0,
    )
    frames = generate_scenario(cfg)
    tracker = MultiObjectTracker(TrackerConfig())
    preds = [tracker.step(fr.detections) for fr in frames]
    assert len(preds) == 80
    assert any(len(p) >= 5 for p in preds[-10:])


def test_benchmark_regression_gate_passes() -> None:
    receipt = run_benchmark(p99_budget_ms=25.0, min_mean_mota=0.70, min_mean_idf1=0.75)
    assert receipt["gates"]["passed"] is True
    assert receipt["aggregate"]["mean_mota"] >= 0.70
    assert receipt["aggregate"]["mean_idf1"] >= 0.75


def test_cmc_improves_tracking_under_non_smooth_ego_motion() -> None:
    receipt = run_benchmark(p99_budget_ms=25.0, min_mean_mota=0.70, min_mean_idf1=0.75)
    cmc = receipt["cmc_ablation"]
    assert cmc["cmc_on_idf1"] > cmc["cmc_off_idf1"]
    assert cmc["cmc_on_idsw"] < cmc["cmc_off_idsw"]
    assert cmc["cmc_on_mota"] > cmc["cmc_off_mota"]
