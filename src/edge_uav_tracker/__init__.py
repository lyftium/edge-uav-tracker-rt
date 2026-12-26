"""Deterministic real-time multi-object tracker for degraded synthetic aerial streams."""

from .hungarian import linear_sum_assignment
from .kalman import ConstantVelocityBoxKalman, bbox_iou
from .metrics import MotSummary, evaluate_mot
from .simulator import Detection, FrameData, ScenarioConfig, generate_scenario
from .tracker import MultiObjectTracker, TrackState, TrackerConfig

__all__ = [
    "ConstantVelocityBoxKalman",
    "Detection",
    "FrameData",
    "MotSummary",
    "MultiObjectTracker",
    "ScenarioConfig",
    "TrackState",
    "TrackerConfig",
    "bbox_iou",
    "evaluate_mot",
    "generate_scenario",
    "linear_sum_assignment",
]
