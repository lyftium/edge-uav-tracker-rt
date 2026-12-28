"""Score 44 paired synthetic sequences with TrackEval and the local evaluator."""

from __future__ import annotations

import argparse
from dataclasses import replace
import json
from pathlib import Path
import statistics
import subprocess

import numpy as np
import scipy
import trackeval
from trackeval.metrics import CLEAR, HOTA, Identity

from edge_uav_tracker.benchmark import DEFAULT_SCENARIOS
from edge_uav_tracker.kalman import bbox_iou
from edge_uav_tracker.metrics import evaluate_mot
from edge_uav_tracker.simulator import generate_scenario
from edge_uav_tracker.tracker import MultiObjectTracker, TrackerConfig

VERSION = "12c8791b303e0a0b50f753af204249e622d0281a"


def compact(seq):
    mapping = {ident: i for i, ident in enumerate(sorted({k for frame in seq for k in frame}))}
    return [np.array([mapping[k] for k in frame], dtype=int) for frame in seq], len(mapping)


def score(gt, pred):
    local = evaluate_mot(gt, pred)
    g, ng = compact(gt)
    p, npred = compact(pred)
    similarity = [
        np.array([[bbox_iou(a, b) for b in detections.values()] for a in truth.values()]).reshape(
            len(truth), len(detections)
        )
        for truth, detections in zip(gt, pred, strict=True)
    ]
    data = dict(
        gt_ids=g,
        tracker_ids=p,
        num_gt_ids=ng,
        num_tracker_ids=npred,
        num_timesteps=len(gt),
        num_gt_dets=sum(map(len, g)),
        num_tracker_dets=sum(map(len, p)),
        similarity_scores=similarity,
    )
    config = {"PRINT_CONFIG": False, "THRESHOLD": 0.5}
    hota = HOTA().eval_sequence(data)
    return {
        "idf1": float(Identity(config.copy()).eval_sequence(data)["IDF1"]),
        "switches": int(CLEAR(config.copy()).eval_sequence(data)["IDSW"]),
        "local_idf1": local.idf1,
        "local_switches": local.id_switches,
        **{key: float(np.mean(hota[key])) for key in ("HOTA", "AssA", "DetA")},
    }


def run_pair(scenario, repeat):
    config = replace(scenario, seed=scenario.seed + 100000 * repeat)
    frames = list(generate_scenario(config))
    # Both methods see the same detections. The evaluator alone uses the truth.
    observations = [[replace(d, gt_id=None) for d in f.detections] for f in frames]
    gt = [f.gt_boxes for f in frames]
    row = {"repeat": repeat, "scenario": scenario.name, "seed": config.seed, "frames": len(gt)}
    for mode in ("motion", "appearance"):
        tracker = MultiObjectTracker(TrackerConfig(use_reid=mode == "appearance"))
        row[mode] = score(gt, [tracker.step(frame) for frame in observations])
    return row


def summary(rows):
    delta = [r["motion"]["switches"] - r["appearance"]["switches"] for r in rows]
    result = dict(
        sequences=len(rows),
        frames=sum(r["frames"] for r in rows),
        improved=sum(d > 0 for d in delta),
        tied=delta.count(0),
        worse=sum(d < 0 for d in delta),
    )
    for mode in ("motion", "appearance"):
        result[mode] = {
            key: (sum if key.endswith("switches") else statistics.mean)(r[mode][key] for r in rows)
            for key in rows[0][mode]
        }
    return result


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    root = Path(trackeval.__file__).resolve().parents[1]
    actual = subprocess.check_output(["git", "-C", str(root), "rev-parse", "HEAD"], text=True)
    if actual.strip() != VERSION:
        raise SystemExit(f"Please check out TrackEval {VERSION}")
    # Upstream uses legacy scalar names. Keep compatibility inside this optional CLI.
    for name, dtype in (("int", int), ("float", float)):
        if name not in vars(np):
            setattr(np, name, dtype)
    original = [run_pair(s, 0) for s in DEFAULT_SCENARIOS]
    extra = [run_pair(s, r) for r in range(1, 11) for s in DEFAULT_SCENARIOS]
    report = {
        "trackeval": VERSION,
        "numpy": np.__version__,
        "scipy": scipy.__version__,
        "original": summary(original),
        "additional": summary(extra),
        "sequences": original + extra,
    }
    args.output.write_text(json.dumps(report, indent=2, allow_nan=False) + "\n", encoding="utf-8")
    print(json.dumps(report["additional"], indent=2))


if __name__ == "__main__":
    main()
