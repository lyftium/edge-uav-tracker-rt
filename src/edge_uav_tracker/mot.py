"""Convert MOTChallenge detection and annotation files into studio sequences."""

from __future__ import annotations

import configparser
import csv
import io
import math

from .studio import MAX_BYTES, MAX_DETECTIONS, MAX_FRAMES, integer, keys, number


def _text(value, name):
    if not isinstance(value, str):
        raise ValueError(f"{name} must be text")
    if len(value.encode("utf-8")) > MAX_BYTES:
        raise ValueError(f"{name} exceeds 8 MB")
    return value.lstrip("\ufeff")


def _float(raw, label):
    try:
        value = float(raw)
    except (TypeError, ValueError, OverflowError) as exc:
        raise ValueError(f"{label} must be a number") from exc
    if not math.isfinite(value):
        raise ValueError(f"{label} must be finite")
    return value


def _int(raw, label, low, high):
    value = _float(raw, label)
    return integer(value, label, low, high)


def convert_mot(data):
    keys(
        data,
        ("seqinfo", "detections", "ground_truth", "start_frame", "max_frames", "unscored_confidence"),
        ("seqinfo", "detections"),
        "MOT import",
    )
    parser = configparser.ConfigParser(interpolation=None)
    try:
        parser.read_string(_text(data["seqinfo"], "seqinfo.ini"))
        info = parser["Sequence"]
        width = _float(info["imWidth"], "imWidth")
        height = _float(info["imHeight"], "imHeight")
        fps = _float(info["frameRate"], "frameRate")
        length = _int(info["seqLength"], "seqLength", 1, 10_000_000)
    except (configparser.Error, KeyError) as exc:
        raise ValueError(f"Invalid seqinfo.ini: {exc}") from exc

    width = number(width, "imWidth", 16, 8192)
    height = number(height, "imHeight", 16, 8192)
    fps = number(fps, "frameRate", 1, 120)
    start = integer(data.get("start_frame", 1), "start_frame", 1, length)
    count = integer(data.get("max_frames", MAX_FRAMES), "max_frames", 1, MAX_FRAMES)
    count = min(count, length - start + 1)
    end = start + count - 1
    fallback = data.get("unscored_confidence")
    if fallback is not None:
        fallback = number(fallback, "unscored_confidence", 0, 1)

    annotated = "ground_truth" in data
    frames = []
    for _ in range(count):
        frame = {"detections": []}
        if annotated:
            frame["ground_truth"] = []
        frames.append(frame)

    report = {
        "sequence": info.get("name", "MOT sequence")[:120],
        "start_frame": start,
        "end_frame": end,
        "sequence_frames": length,
        "clipped_boxes": 0,
        "outside_boxes": 0,
        "ignored_annotations": 0,
        "discarded_low_score_detections": 0,
        "unscored_detections": 0,
    }

    def read(text, ground_truth=False):
        name = "ground truth" if ground_truth else "detections"
        seen = set()
        reader = csv.reader(io.StringIO(_text(text, name)))
        for line, row in enumerate(reader, 1):
            label = f"{name}, line {line}"
            if not row or (len(row) == 1 and not row[0].strip()):
                continue
            if len(row) < 7:
                raise ValueError(f"{label}: expected at least 7 comma-separated fields")
            frame_id = _int(row[0], label + " frame", 1, length)
            if not start <= frame_id <= end:
                continue
            object_id = _int(row[1], label + " id", -1, 2**31 - 1)
            x, y, w, h = [
                _float(v, label + " bounding box") for v in row[2:6]
            ]
            if w <= 0 or h <= 0:
                raise ValueError(f"{label}: bounding box width and height must be positive")
            confidence = _float(row[6], label + " confidence")
            frame = frames[frame_id - start]

            if ground_truth:
                if object_id < 0:
                    raise ValueError(f"{label}: annotation id must be non-negative")
                if confidence not in (0, 1):
                    raise ValueError(f"{label}: annotation flag must be 0 or 1")
                if confidence == 0:
                    report["ignored_annotations"] += 1
                    continue
                if (frame_id, object_id) in seen:
                    raise ValueError(f"{label}: duplicate annotation id {object_id}")
                seen.add((frame_id, object_id))
            else:
                if confidence == -1:
                    if fallback is None:
                        raise ValueError(
                            f"{label}: detection has no confidence score; "
                            "set a confidence value for unscored detections"
                        )
                    confidence = fallback
                    report["unscored_detections"] += 1
                elif not 0 <= confidence <= 1:
                    raise ValueError(f"{label}: detection confidence must be between 0 and 1")

            original = [x, y, x + w, y + h]
            clipped = [
                max(0.0, min(width, x)),
                max(0.0, min(height, y)),
                max(0.0, min(width, x + w)),
                max(0.0, min(height, y + h)),
            ]
            if clipped[2] <= clipped[0] or clipped[3] <= clipped[1]:
                report["outside_boxes"] += 1
                continue
            if clipped != original:
                report["clipped_boxes"] += 1
            if ground_truth:
                frame["ground_truth"].append({"id": object_id, "bbox": clipped})
                if len(frame["ground_truth"]) > MAX_DETECTIONS:
                    raise ValueError(
                        f"{label}: more than {MAX_DETECTIONS} active annotations in one frame"
                    )
            else:
                frame["detections"].append({"bbox": clipped, "score": confidence})

    read(data["detections"])
    if annotated:
        read(data["ground_truth"], ground_truth=True)
    for frame in frames:
        detections = frame["detections"]
        if len(detections) > MAX_DETECTIONS:
            detections.sort(key=lambda d: d["score"], reverse=True)
            report["discarded_low_score_detections"] += len(detections) - MAX_DETECTIONS
            del detections[MAX_DETECTIONS:]

    return {"width": width, "height": height, "fps": fps, "frames": frames}, report
