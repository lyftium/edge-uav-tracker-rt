"""CLEAR MOT (MOTA, MOTP, ID switches) + IDF1 evaluator in pure Python stdlib."""

from __future__ import annotations

from collections import defaultdict
from dataclasses import dataclass

from .hungarian import linear_sum_assignment
from .kalman import BBox, bbox_iou


@dataclass(frozen=True)
class MotSummary:
    num_frames: int
    total_gt: int
    total_pred: int
    true_positives: int
    false_positives: int
    false_negatives: int
    id_switches: int
    mota: float
    motp: float
    idf1: float


def evaluate_mot(
    gt_seq: list[dict[int, BBox]],
    pred_seq: list[dict[int, BBox]],
    *,
    iou_thresh: float = 0.5,
) -> MotSummary:
    """Compute CLEAR MOT (MOTA, MOTP, IDSW) and exact global IDF1 over a sequence."""
    if len(gt_seq) != len(pred_seq):
        raise ValueError("gt_seq and pred_seq must have equal length")

    total_gt = 0
    total_pred = 0
    tp = 0
    fp = 0
    fn = 0
    idsw = 0
    iou_sum = 0.0
    last_gt_to_pred: dict[int, int] = {}

    # Global co-occurrence counts for IDF1
    pair_matches: dict[tuple[int, int], int] = defaultdict(int)
    gt_counts: dict[int, int] = defaultdict(int)
    pred_counts: dict[int, int] = defaultdict(int)

    for gt_map, pred_map in zip(gt_seq, pred_seq):
        gt_ids = sorted(gt_map.keys())
        pred_ids = sorted(pred_map.keys())
        total_gt += len(gt_ids)
        total_pred += len(pred_ids)
        for gid in gt_ids:
            gt_counts[gid] += 1
        for pid in pred_ids:
            pred_counts[pid] += 1

        if not gt_ids or not pred_ids:
            fp += len(pred_ids)
            fn += len(gt_ids)
            continue

        invalid = 1e6
        cost: list[list[float]] = []
        ious: list[list[float]] = []
        for gid in gt_ids:
            gb = gt_map[gid]
            row_c: list[float] = []
            row_i: list[float] = []
            for pid in pred_ids:
                iou = bbox_iou(gb, pred_map[pid])
                row_i.append(iou)
                row_c.append(1.0 - iou if iou >= iou_thresh else invalid)
            cost.append(row_c)
            ious.append(row_i)

        matched = 0
        for r, c in linear_sum_assignment(cost):
            if cost[r][c] < invalid * 0.5:
                gid = gt_ids[r]
                pid = pred_ids[c]
                matched += 1
                iou_sum += ious[r][c]
                pair_matches[(gid, pid)] += 1
                prev = last_gt_to_pred.get(gid)
                if prev is not None and prev != pid:
                    idsw += 1
                last_gt_to_pred[gid] = pid

        tp += matched
        fn += len(gt_ids) - matched
        fp += len(pred_ids) - matched

    mota = 1.0 - (fn + fp + idsw) / total_gt if total_gt > 0 else 0.0
    motp = iou_sum / tp if tp > 0 else 0.0

    # Global bipartite assignment maximizing matched IDTP
    all_gids = sorted(gt_counts.keys())
    all_pids = sorted(pred_counts.keys())
    idtp = 0
    if all_gids and all_pids:
        max_w = max(pair_matches.values(), default=0)
        id_cost = [
            [float(max_w - pair_matches.get((gid, pid), 0)) for pid in all_pids]
            for gid in all_gids
        ]
        for r, c in linear_sum_assignment(id_cost):
            idtp += pair_matches.get((all_gids[r], all_pids[c]), 0)
    denom_idf1 = total_gt + total_pred
    idf1 = (2.0 * idtp) / denom_idf1 if denom_idf1 > 0 else 0.0

    return MotSummary(
        num_frames=len(gt_seq),
        total_gt=total_gt,
        total_pred=total_pred,
        true_positives=tp,
        false_positives=fp,
        false_negatives=fn,
        id_switches=idsw,
        mota=round(mota, 4),
        motp=round(motp, 4),
        idf1=round(idf1, 4),
    )
