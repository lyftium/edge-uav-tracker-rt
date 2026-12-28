"""CLI benchmark runner with deterministic scenarios, Re-ID ablation, p95/p99 latency budget, and CI gate."""

from __future__ import annotations

import argparse
import json
import platform
import time
from dataclasses import asdict
from pathlib import Path

from .metrics import evaluate_mot
from .simulator import ScenarioConfig, generate_scenario
from .tracker import MultiObjectTracker, TrackerConfig

DEFAULT_SCENARIOS: tuple[ScenarioConfig, ...] = (
    ScenarioConfig(
        name="nominal_patrol",
        seed=42,
        num_frames=120,
        num_targets=8,
        pos_noise_px=2.0,
        dropout_prob=0.05,
        occlusion_prob=0.02,
        clutter_rate=1.0,
    ),
    ScenarioConfig(
        name="degraded_clutter_occlusion",
        seed=1337,
        num_frames=120,
        num_targets=10,
        pos_noise_px=3.5,
        dropout_prob=0.10,
        occlusion_prob=0.05,
        occlusion_len=4,
        clutter_rate=3.0,
    ),
    ScenarioConfig(
        name="crossing_reid_stress",
        seed=31415,
        num_frames=120,
        num_targets=10,
        pos_noise_px=3.0,
        dropout_prob=0.06,
        occlusion_prob=0.06,
        occlusion_len=4,
        clutter_rate=2.0,
        crossing_pairs=True,
    ),
    ScenarioConfig(
        name="dense_swarm_stress",
        seed=2026,
        num_frames=120,
        num_targets=16,
        pos_noise_px=3.0,
        dropout_prob=0.08,
        occlusion_prob=0.04,
        occlusion_len=4,
        clutter_rate=2.5,
    ),
)


CMC_SCENARIO = ScenarioConfig(
    name="non_smooth_ego_motion_cmc",
    seed=7777,
    num_frames=120,
    num_targets=10,
    pos_noise_px=2.5,
    dropout_prob=0.06,
    occlusion_prob=0.03,
    occlusion_len=3,
    clutter_rate=1.5,
    camera_slew_px=38.0,
    camera_roll_deg=3.0,
    cmc_noise_px=0.8,
)


def _percentile(sorted_vals: list[float], pct: float) -> float:
    if not sorted_vals:
        return 0.0
    idx = min(len(sorted_vals) - 1, max(0, int(round((pct / 100.0) * (len(sorted_vals) - 1)))))
    return sorted_vals[idx]


def _run_suite(scenarios: tuple[ScenarioConfig, ...], cfg: TrackerConfig) -> list[dict[str, object]]:
    reports = []
    for sc in scenarios:
        frames = generate_scenario(sc)
        tracker = MultiObjectTracker(cfg)
        gt_seq = []
        pred_seq = []
        latencies_ms: list[float] = []

        for fr in frames:
            t0 = time.perf_counter()
            preds = tracker.step(
                fr.detections,
                camera_shift=fr.camera_shift,
                camera_rot_rad=fr.camera_rot_rad,
            )
            dt_ms = (time.perf_counter() - t0) * 1000.0
            latencies_ms.append(dt_ms)
            gt_seq.append(fr.gt_boxes)
            pred_seq.append(preds)

        lat_sorted = sorted(latencies_ms)
        summary = evaluate_mot(gt_seq, pred_seq)
        reports.append(
            {
                "scenario": sc.name,
                "seed": sc.seed,
                "num_frames": sc.num_frames,
                "num_targets": sc.num_targets,
                "metrics": asdict(summary),
                "latency_ms": {
                    "p50": round(_percentile(lat_sorted, 50.0), 3),
                    "p95": round(_percentile(lat_sorted, 95.0), 3),
                    "p99": round(_percentile(lat_sorted, 99.0), 3),
                    "max": round(lat_sorted[-1], 3),
                },
            }
        )
    return reports


def run_benchmark(
    scenarios: tuple[ScenarioConfig, ...] = DEFAULT_SCENARIOS,
    *,
    p99_budget_ms: float = 15.0,
    min_mean_mota: float = 0.70,
    min_mean_idf1: float = 0.75,
) -> dict[str, object]:
    reid_reports = _run_suite(scenarios, TrackerConfig(use_reid=True))
    motion_only_reports = _run_suite(scenarios, TrackerConfig(use_reid=False))

    mean_mota = round(sum(r["metrics"]["mota"] for r in reid_reports) / len(reid_reports), 4)
    mean_idf1 = round(sum(r["metrics"]["idf1"] for r in reid_reports) / len(reid_reports), 4)
    worst_p99 = round(max(r["latency_ms"]["p99"] for r in reid_reports), 3)
    total_idsw = sum(r["metrics"]["id_switches"] for r in reid_reports)

    motion_idf1 = round(
        sum(r["metrics"]["idf1"] for r in motion_only_reports) / len(motion_only_reports), 4
    )
    motion_idsw = sum(r["metrics"]["id_switches"] for r in motion_only_reports)

    cmc_on = _run_suite((CMC_SCENARIO,), TrackerConfig(use_reid=True, use_cmc=True))[0]
    cmc_off = _run_suite((CMC_SCENARIO,), TrackerConfig(use_reid=True, use_cmc=False))[0]

    gate_pass = (
        mean_mota >= min_mean_mota
        and mean_idf1 >= min_mean_idf1
        and worst_p99 <= p99_budget_ms
    )

    return {
        "benchmark": "edge-uav-tracker-rt",
        "python": platform.python_version(),
        "machine": platform.machine(),
        "synthetic_only": True,
        "gates": {
            "min_mean_mota": min_mean_mota,
            "min_mean_idf1": min_mean_idf1,
            "p99_budget_ms": p99_budget_ms,
            "passed": gate_pass,
        },
        "aggregate": {
            "mean_mota": mean_mota,
            "mean_idf1": mean_idf1,
            "total_id_switches": total_idsw,
            "worst_p99_ms": worst_p99,
        },
        "reid_ablation": {
            "motion_only_mean_idf1": motion_idf1,
            "motion_plus_reid_mean_idf1": mean_idf1,
            "motion_only_total_idsw": motion_idsw,
            "motion_plus_reid_total_idsw": total_idsw,
        },
        "cmc_ablation": {
            "scenario": CMC_SCENARIO.name,
            "camera_slew_px": CMC_SCENARIO.camera_slew_px,
            "camera_roll_deg": CMC_SCENARIO.camera_roll_deg,
            "cmc_off_mota": cmc_off["metrics"]["mota"],
            "cmc_on_mota": cmc_on["metrics"]["mota"],
            "cmc_off_idf1": cmc_off["metrics"]["idf1"],
            "cmc_on_idf1": cmc_on["metrics"]["idf1"],
            "cmc_off_idsw": cmc_off["metrics"]["id_switches"],
            "cmc_on_idsw": cmc_on["metrics"]["id_switches"],
            "cmc_on_p99_ms": cmc_on["latency_ms"]["p99"],
        },
        "scenarios": reid_reports,
    }


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description="Run deterministic edge-uav-tracker-rt benchmark.")
    parser.add_argument("--out", type=Path, default=None, help="Optional JSON receipt output path.")
    parser.add_argument("--p99-budget-ms", type=float, default=15.0)
    parser.add_argument("--min-mota", type=float, default=0.70)
    parser.add_argument("--min-idf1", type=float, default=0.75)
    args = parser.parse_args(argv)

    receipt = run_benchmark(
        p99_budget_ms=args.p99_budget_ms,
        min_mean_mota=args.min_mota,
        min_mean_idf1=args.min_idf1,
    )
    payload = json.dumps(receipt, indent=2, sort_keys=False)
    if args.out is not None:
        args.out.parent.mkdir(parents=True, exist_ok=True)
        args.out.write_text(payload + "\n", encoding="utf-8")
    print(payload)
    return 0 if receipt["gates"]["passed"] else 1


if __name__ == "__main__":
    raise SystemExit(main())
