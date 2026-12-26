"""Deterministic synthetic aerial multi-target stream generator with noise, occlusions, clutter, and Re-ID descriptors."""

from __future__ import annotations

import math
import random
from dataclasses import dataclass

from .kalman import BBox

EMBED_DIM = 16


def _normalize(vec: list[float]) -> tuple[float, ...]:
    norm = math.sqrt(sum(v * v for v in vec))
    if norm <= 1e-12:
        return tuple([0.0] * len(vec))
    return tuple(v / norm for v in vec)


def cosine_distance(a: tuple[float, ...], b: tuple[float, ...]) -> float:
    """Return 1 - cos(a, b) in [0, 2] for unit-normalized descriptors."""
    if not a or not b or len(a) != len(b):
        return 1.0
    dot = sum(x * y for x, y in zip(a, b))
    return max(0.0, min(2.0, 1.0 - dot))


@dataclass(frozen=True)
class Detection:
    bbox: BBox
    score: float
    gt_id: int | None = None  # None for synthetic clutter / false alarm
    embedding: tuple[float, ...] = ()


@dataclass(frozen=True)
class FrameData:
    frame_idx: int
    gt_boxes: dict[int, BBox]
    detections: list[Detection]


@dataclass(frozen=True)
class ScenarioConfig:
    name: str
    seed: int
    num_frames: int = 120
    num_targets: int = 8
    width: float = 1280.0
    height: float = 720.0
    pos_noise_px: float = 2.5
    size_noise_px: float = 1.5
    dropout_prob: float = 0.08
    occlusion_prob: float = 0.04
    occlusion_len: int = 5
    clutter_rate: float = 1.5
    embed_noise: float = 0.18
    crossing_pairs: bool = False


def _clamp_box(cx: float, cy: float, w: float, h: float, width: float, height: float) -> BBox:
    x1 = max(0.0, min(width - 2.0, cx - 0.5 * w))
    y1 = max(0.0, min(height - 2.0, cy - 0.5 * h))
    x2 = max(x1 + 2.0, min(width, cx + 0.5 * w))
    y2 = max(y1 + 2.0, min(height, cy + 0.5 * h))
    return (x1, y1, x2, y2)


def generate_scenario(cfg: ScenarioConfig) -> list[FrameData]:
    """Generate a reproducible degraded aerial frame sequence with synthetic Re-ID embeddings."""
    rng = random.Random(cfg.seed)
    targets = []
    for tid in range(1, cfg.num_targets + 1):
        if cfg.crossing_pairs:
            # Place targets in opposing pairs that cross near the center of the FOV
            pair_idx = (tid - 1) // 2
            side = (tid - 1) % 2
            base_y = 140.0 + (pair_idx * 110.0) % (cfg.height - 260.0)
            cx = 160.0 if side == 0 else cfg.width - 160.0
            cy = base_y + (20.0 if side == 0 else -20.0)
            vx = 6.5 if side == 0 else -6.5
            vy = -0.35 if side == 0 else 0.35
        else:
            cx = rng.uniform(120.0, cfg.width - 120.0)
            cy = rng.uniform(100.0, cfg.height - 100.0)
            speed = rng.uniform(3.0, 9.0)
            angle = rng.uniform(0.0, 2.0 * math.pi)
            vx = speed * math.cos(angle)
            vy = speed * math.sin(angle)
        w = rng.uniform(28.0, 46.0)
        h = rng.uniform(24.0, 38.0)
        base_embed = _normalize([rng.gauss(0.0, 1.0) for _ in range(EMBED_DIM)])
        targets.append(
            {
                "id": tid,
                "cx": cx,
                "cy": cy,
                "vx": vx,
                "vy": vy,
                "w": w,
                "h": h,
                "occluded_left": 0,
                "embed": base_embed,
            }
        )

    frames: list[FrameData] = []
    for frame_idx in range(cfg.num_frames):
        gt_boxes: dict[int, BBox] = {}
        detections: list[Detection] = []

        for t in targets:
            turn_sigma = 0.015 if cfg.crossing_pairs else 0.03
            turn = rng.gauss(0.0, turn_sigma)
            cos_t, sin_t = math.cos(turn), math.sin(turn)
            nvx = t["vx"] * cos_t - t["vy"] * sin_t
            nvy = t["vx"] * sin_t + t["vy"] * cos_t
            t["vx"], t["vy"] = nvx, nvy
            t["cx"] += t["vx"]
            t["cy"] += t["vy"]

            if t["cx"] < 40.0 or t["cx"] > cfg.width - 40.0:
                t["vx"] = -t["vx"]
                t["cx"] = max(40.0, min(cfg.width - 40.0, t["cx"]))
            if t["cy"] < 40.0 or t["cy"] > cfg.height - 40.0:
                t["vy"] = -t["vy"]
                t["cy"] = max(40.0, min(cfg.height - 40.0, t["cy"]))

            gt_box = _clamp_box(t["cx"], t["cy"], t["w"], t["h"], cfg.width, cfg.height)
            gt_boxes[t["id"]] = gt_box

            if t["occluded_left"] > 0:
                t["occluded_left"] -= 1
                continue
            if frame_idx > 5 and rng.random() < cfg.occlusion_prob:
                t["occluded_left"] = cfg.occlusion_len - 1
                continue
            if rng.random() < cfg.dropout_prob:
                continue

            ncx = t["cx"] + rng.gauss(0.0, cfg.pos_noise_px)
            ncy = t["cy"] + rng.gauss(0.0, cfg.pos_noise_px)
            nw = max(10.0, t["w"] + rng.gauss(0.0, cfg.size_noise_px))
            nh = max(10.0, t["h"] + rng.gauss(0.0, cfg.size_noise_px))
            score = max(0.35, min(0.99, rng.gauss(0.84, 0.08)))
            noisy_embed = _normalize([v + rng.gauss(0.0, cfg.embed_noise) for v in t["embed"]])
            detections.append(
                Detection(
                    bbox=_clamp_box(ncx, ncy, nw, nh, cfg.width, cfg.height),
                    score=score,
                    gt_id=t["id"],
                    embedding=noisy_embed,
                )
            )

        clutter_n = 0
        if cfg.clutter_rate > 0.0:
            threshold = math.exp(-cfg.clutter_rate)
            prod = 1.0
            while True:
                prod *= rng.random()
                if prod <= threshold:
                    break
                clutter_n += 1
        for _ in range(clutter_n):
            ccx = rng.uniform(30.0, cfg.width - 30.0)
            ccy = rng.uniform(30.0, cfg.height - 30.0)
            cw = rng.uniform(18.0, 44.0)
            ch = rng.uniform(16.0, 38.0)
            cscore = max(0.15, min(0.75, rng.gauss(0.42, 0.14)))
            cembed = _normalize([rng.gauss(0.0, 1.0) for _ in range(EMBED_DIM)])
            detections.append(
                Detection(
                    bbox=_clamp_box(ccx, ccy, cw, ch, cfg.width, cfg.height),
                    score=cscore,
                    gt_id=None,
                    embedding=cembed,
                )
            )

        rng.shuffle(detections)
        frames.append(FrameData(frame_idx=frame_idx, gt_boxes=gt_boxes, detections=detections))
    return frames
