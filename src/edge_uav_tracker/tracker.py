"""Real-time Kalman + Hungarian (IoU + Mahalanobis + optional Re-ID cosine) multi-object tracker."""

from __future__ import annotations

import math
from dataclasses import dataclass

from .hungarian import linear_sum_assignment
from .kalman import BBox, ConstantVelocityBoxKalman, bbox_iou
from .simulator import Detection, cosine_distance


def _ema_normalize(prev: tuple[float, ...], cur: tuple[float, ...], alpha: float) -> tuple[float, ...]:
    if not cur:
        return prev
    if not prev or len(prev) != len(cur):
        return cur
    blended = [(1.0 - alpha) * p + alpha * c for p, c in zip(prev, cur)]
    norm = math.sqrt(sum(v * v for v in blended))
    if norm <= 1e-12:
        return cur
    return tuple(v / norm for v in blended)


@dataclass(frozen=True)
class TrackerConfig:
    det_score_thresh: float = 0.50
    high_score_thresh: float = 0.65
    iou_gate: float = 0.15
    maha_gate: float = 25.0
    use_reid: bool = True
    use_cmc: bool = True
    reid_weight: float = 0.45
    reid_gate: float = 0.45
    reid_ema_alpha: float = 0.20
    min_hits: int = 2
    max_age: int = 8
    q_pos: float = 1.5
    q_vel: float = 4.0
    r_meas: float = 9.0


@dataclass
class TrackState:
    track_id: int
    kf: ConstantVelocityBoxKalman
    hits: int = 1
    age: int = 1
    time_since_update: int = 0
    last_score: float = 1.0
    embedding: tuple[float, ...] = ()

    @property
    def bbox(self) -> BBox:
        return self.kf.bbox()


class MultiObjectTracker:
    """Deterministic online tracker with gated Hungarian matching and optional appearance Re-ID."""

    def __init__(self, config: TrackerConfig | None = None) -> None:
        self.cfg = config or TrackerConfig()
        self._next_id = 1
        self._tracks: list[TrackState] = []

    def reset(self) -> None:
        self._next_id = 1
        self._tracks.clear()

    def _associate(
        self,
        track_indices: list[int],
        det_indices: list[int],
        detections: list[Detection],
    ) -> tuple[list[tuple[int, int]], list[int], list[int]]:
        if not track_indices or not det_indices:
            return [], list(track_indices), list(det_indices)

        invalid_cost = 1e6
        cost_matrix: list[list[float]] = []
        for ti in track_indices:
            tr = self._tracks[ti]
            tb = tr.bbox
            row: list[float] = []
            for di in det_indices:
                det = detections[di]
                db = det.bbox
                iou = bbox_iou(tb, db)
                maha = tr.kf.mahalanobis_sq(db)
                motion_ok = iou >= self.cfg.iou_gate or maha <= self.cfg.maha_gate
                if not motion_ok:
                    row.append(invalid_cost)
                    continue

                motion_cost = (1.0 - iou) + 0.02 * min(maha, self.cfg.maha_gate)
                if self.cfg.use_reid and tr.embedding and det.embedding:
                    cos_d = cosine_distance(tr.embedding, det.embedding)
                    if cos_d > self.cfg.reid_gate and iou < 0.55:
                        row.append(invalid_cost)
                        continue
                    w = self.cfg.reid_weight
                    cost = (1.0 - w) * motion_cost + w * cos_d
                else:
                    cost = motion_cost
                row.append(cost)
            cost_matrix.append(row)

        matched_pairs = linear_sum_assignment(cost_matrix)
        matches: list[tuple[int, int]] = []
        matched_t: set[int] = set()
        matched_d: set[int] = set()
        for r, c in matched_pairs:
            if cost_matrix[r][c] < invalid_cost * 0.5:
                ti = track_indices[r]
                di = det_indices[c]
                matches.append((ti, di))
                matched_t.add(ti)
                matched_d.add(di)

        unmatched_t = [ti for ti in track_indices if ti not in matched_t]
        unmatched_d = [di for di in det_indices if di not in matched_d]
        return matches, unmatched_t, unmatched_d

    def step(
        self,
        detections: list[Detection],
        dt: float = 1.0,
        *,
        camera_shift: tuple[float, float] = (0.0, 0.0),
        camera_rot_rad: float = 0.0,
    ) -> dict[int, BBox]:
        """Advance one frame and return confirmed active {track_id: bbox}."""
        use_cmc = self.cfg.use_cmc and (camera_shift != (0.0, 0.0) or camera_rot_rad != 0.0)
        for tr in self._tracks:
            tr.kf.predict(dt)
            if use_cmc:
                tr.kf.apply_cmc(camera_shift[0], camera_shift[1], camera_rot_rad)
            tr.age += 1
            tr.time_since_update += 1

        high_dets = [i for i, d in enumerate(detections) if d.score >= self.cfg.high_score_thresh]
        low_dets = [
            i
            for i, d in enumerate(detections)
            if self.cfg.det_score_thresh <= d.score < self.cfg.high_score_thresh
        ]
        all_tracks = list(range(len(self._tracks)))

        matches_1, unmatched_t, unmatched_high = self._associate(all_tracks, high_dets, detections)
        for ti, di in matches_1:
            tr = self._tracks[ti]
            det = detections[di]
            tr.kf.update(det.bbox)
            tr.hits += 1
            tr.time_since_update = 0
            tr.last_score = det.score
            tr.embedding = _ema_normalize(tr.embedding, det.embedding, self.cfg.reid_ema_alpha)

        matches_2, unmatched_t, _ = self._associate(unmatched_t, low_dets, detections)
        for ti, di in matches_2:
            tr = self._tracks[ti]
            det = detections[di]
            tr.kf.update(det.bbox)
            tr.hits += 1
            tr.time_since_update = 0
            tr.last_score = det.score
            tr.embedding = _ema_normalize(tr.embedding, det.embedding, self.cfg.reid_ema_alpha)

        for di in unmatched_high:
            d = detections[di]
            kf = ConstantVelocityBoxKalman(
                d.bbox,
                q_pos=self.cfg.q_pos,
                q_vel=self.cfg.q_vel,
                r_meas=self.cfg.r_meas,
            )
            self._tracks.append(
                TrackState(
                    track_id=self._next_id,
                    kf=kf,
                    last_score=d.score,
                    embedding=d.embedding,
                )
            )
            self._next_id += 1

        self._tracks = [tr for tr in self._tracks if tr.time_since_update <= self.cfg.max_age]

        outputs: dict[int, BBox] = {}
        for tr in self._tracks:
            if tr.hits >= self.cfg.min_hits and tr.time_since_update <= 2:
                outputs[tr.track_id] = tr.bbox
        return outputs
