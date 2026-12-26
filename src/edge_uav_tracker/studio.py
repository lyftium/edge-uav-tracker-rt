"""Interactive drone tracking studio for simulated scenes and external detections."""

from __future__ import annotations

import argparse
import json
import math
import sys
import threading
from dataclasses import asdict, replace
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path

from .benchmark import DEFAULT_SCENARIOS
from .metrics import evaluate_mot
from .simulator import Detection, FrameData, generate_scenario
from .tracker import MultiObjectTracker, TrackerConfig

MAX_BYTES = 8_000_000
MAX_FRAMES = 300
MAX_DETECTIONS = 80
PRESETS = {s.name: s for s in DEFAULT_SCENARIOS}
TITLES = {
    "nominal_patrol": "Clear patrol",
    "degraded_clutter_occlusion": "Occlusions and false detections",
    "crossing_reid_stress": "Crossing objects",
    "dense_swarm_stress": "Dense scene",
}


def number(value, name, low, high):
    if isinstance(value, bool) or not isinstance(value, (int, float)):
        raise ValueError(f"{name} must be a number")
    try:
        result = float(value)
    except OverflowError as exc:
        raise ValueError(f"{name} is out of range") from exc
    if not math.isfinite(result) or not low <= result <= high:
        raise ValueError(f"{name} must be between {low:g} and {high:g}")
    return result


def integer(value, name, low, high):
    result = number(value, name, low, high)
    if not result.is_integer():
        raise ValueError(f"{name} must be an integer")
    return int(result)


def keys(value, allowed, required, name):
    if not isinstance(value, dict):
        raise ValueError(f"{name} must be an object")
    unknown = set(value) - set(allowed)
    missing = set(required) - set(value)
    if unknown:
        raise ValueError(f"{name}: unknown fields: {', '.join(sorted(unknown))}")
    if missing:
        raise ValueError(f"{name}: missing fields: {', '.join(sorted(missing))}")


def box(value, width, height, name):
    if not isinstance(value, (list, tuple)) or len(value) != 4:
        raise ValueError(f"{name} must be [x1, y1, x2, y2]")
    x1 = number(value[0], name, 0, width)
    y1 = number(value[1], name, 0, height)
    x2 = number(value[2], name, 0, width)
    y2 = number(value[3], name, 0, height)
    if x2 <= x1 or y2 <= y1:
        raise ValueError(f"{name} must have positive width and height")
    return (x1, y1, x2, y2)


def parse_sequence(data):
    keys(data, ("width", "height", "fps", "frames"), ("width", "height", "frames"), "Sequence")
    width = number(data["width"], "width", 16, 8192)
    height = number(data["height"], "height", 16, 8192)
    fps = number(data.get("fps", 20), "fps", 1, 120)
    raw_frames = data["frames"]
    if not isinstance(raw_frames, list) or not 1 <= len(raw_frames) <= MAX_FRAMES:
        raise ValueError(f"frames must contain between 1 and {MAX_FRAMES} frames")
    frames = []
    annotated = None
    for i, raw in enumerate(raw_frames):
        name = f"Frame {i}"
        keys(raw, ("detections", "ground_truth"), ("detections",), name)
        has_gt = "ground_truth" in raw
        if annotated is None:
            annotated = has_gt
        elif annotated != has_gt:
            raise ValueError("Provide ground_truth for every frame or for none")
        detections = raw["detections"]
        if not isinstance(detections, list) or len(detections) > MAX_DETECTIONS:
            raise ValueError(f"{name}: detections must be a list of at most {MAX_DETECTIONS}")
        parsed = []
        for j, det in enumerate(detections):
            label = f"{name}, detection {j}"
            keys(det, ("bbox", "score", "embedding"), ("bbox", "score"), label)
            bbox = box(det["bbox"], width, height, label + " bbox")
            score = number(det["score"], label + " score", 0, 1)
            embedding = det.get("embedding", [])
            if not isinstance(embedding, list) or len(embedding) not in (0, 16):
                raise ValueError(f"{label}: embedding must contain 16 values or be omitted")
            values = [number(v, label + " embedding", -1e6, 1e6) for v in embedding]
            if values:
                norm = math.sqrt(sum(v * v for v in values))
                if norm <= 1e-12:
                    raise ValueError(f"{label}: embedding must not be a zero vector")
                values = [v / norm for v in values]
            parsed.append(Detection(bbox=bbox, score=score, embedding=tuple(values)))
        gt = {}
        if has_gt:
            raw_gt = raw["ground_truth"]
            if not isinstance(raw_gt, list) or len(raw_gt) > MAX_DETECTIONS:
                raise ValueError(f"{name}: ground_truth must be a list of at most {MAX_DETECTIONS}")
            for obj in raw_gt:
                keys(obj, ("id", "bbox"), ("id", "bbox"), name + " ground_truth")
                oid = integer(obj["id"], name + " object id", 0, 2**31 - 1)
                if oid in gt:
                    raise ValueError(f"{name}: duplicate ground_truth id {oid}")
                gt[oid] = box(obj["bbox"], width, height, name + " ground_truth bbox")
        frames.append(FrameData(frame_idx=i, gt_boxes=gt, detections=parsed))
    return frames, width, height, fps, bool(annotated)


def sample_sequence(scenario="crossing_reid_stress"):
    cfg = PRESETS[scenario]
    frames = generate_scenario(cfg)
    return {
        "width": cfg.width,
        "height": cfg.height,
        "fps": 20,
        "frames": [
            {
                "detections": [
                    {
                        "bbox": list(d.bbox),
                        "score": d.score,
                        "embedding": list(d.embedding),
                    }
                    for d in f.detections
                ],
                "ground_truth": [
                    {"id": oid, "bbox": list(b)} for oid, b in f.gt_boxes.items()
                ],
            }
            for f in frames
        ],
    }


def rounded(b):
    return [round(float(v), 2) for v in b]


def analyze(options):
    keys(
        options,
        ("scenario", "seed", "targets", "dropout", "clutter", "max_age", "sequence", "mot"),
        (),
        "Request",
    )
    import_report = None
    if "mot" in options:
        if set(options) - {"mot", "max_age"}:
            raise ValueError("MOT import cannot be combined with other sequence settings")
        from .mot import convert_mot
        converted, import_report = convert_mot(options["mot"])
        options = {"sequence": converted, **({"max_age": options["max_age"]} if "max_age" in options else {})}
    max_age = integer(options.get("max_age", 8), "max_age", 1, 30)
    if "sequence" in options:
        extra = set(options) - {"sequence", "max_age"}
        if extra:
            raise ValueError("Simulation settings cannot be combined with an imported sequence")
        frames, width, height, fps, annotated = parse_sequence(options["sequence"])
        title = "Imported detections"
        source = "imported"
    else:
        scenario = options.get("scenario", "crossing_reid_stress")
        if not isinstance(scenario, str) or scenario not in PRESETS:
            raise ValueError("Unknown scenario")
        cfg = PRESETS[scenario]
        changes = {}
        if "seed" in options:
            changes["seed"] = integer(options["seed"], "seed", 0, 2**31 - 1)
        if "targets" in options:
            changes["num_targets"] = integer(options["targets"], "targets", 1, 24)
        if "dropout" in options:
            changes["dropout_prob"] = number(options["dropout"], "dropout", 0, 0.8)
        if "clutter" in options:
            changes["clutter_rate"] = number(options["clutter"], "clutter", 0, 8)
        cfg = replace(cfg, **changes)
        frames = generate_scenario(cfg)
        width, height, fps = cfg.width, cfg.height, 20
        annotated = True
        title = TITLES[scenario]
        source = "synthetic"

    output = [
        {
            "detections": [
                {"bbox": rounded(d.bbox), "score": round(d.score, 3)}
                for d in f.detections
            ],
            "ground_truth": [
                {"id": oid, "bbox": rounded(b)} for oid, b in f.gt_boxes.items()
            ],
        }
        for f in frames
    ]
    modes = {}
    for mode, use_reid in (("appearance", True), ("motion", False)):
        tracker = MultiObjectTracker(TrackerConfig(use_reid=use_reid, max_age=max_age))
        predictions = []
        recorded = []
        for frame in frames:
            # Ground-truth identities are never passed to the tracker.
            detections = [replace(d, gt_id=None) for d in frame.detections]
            pred = tracker.step(detections)
            predictions.append(pred)
            states = {tr.track_id: tr for tr in tracker._tracks}
            recorded.append([
                {
                    "id": tid,
                    "bbox": rounded(b),
                    "coasting": states[tid].time_since_update > 0,
                    "score": round(states[tid].last_score, 3),
                }
                for tid, b in pred.items()
            ])
        metrics = None
        if annotated and any(f.gt_boxes for f in frames):
            metrics = asdict(evaluate_mot([f.gt_boxes for f in frames], predictions))
        modes[mode] = {"frames": recorded, "metrics": metrics}

    result = {
        "title": title,
        "source": source,
        "width": width,
        "height": height,
        "fps": fps,
        "has_appearance": any(d.embedding for f in frames for d in f.detections),
        "frames": output,
        "modes": modes,
    }
    if import_report is not None:
        result["title"] = import_report["sequence"]
        result["import_report"] = import_report
    return result


def render_html(replays, live=False):
    template = Path(__file__).with_name("studio.html").read_text(encoding="utf-8")
    payload = json.dumps(
        {"replays": replays, "live": live},
        separators=(",", ":"),
        allow_nan=False,
    )
    payload = payload.replace("&", "\\u0026").replace("<", "\\u003c").replace(">", "\\u003e")
    return template.replace("__STUDIO_DATA__", payload)


class StudioHandler(BaseHTTPRequestHandler):
    def send_body(self, status, body, content_type):
        data = body.encode("utf-8")
        self.send_response(status)
        self.send_header("Content-Type", content_type)
        self.send_header("Content-Length", str(len(data)))
        self.send_header("Cache-Control", "no-store")
        self.send_header("X-Content-Type-Options", "nosniff")
        self.end_headers()
        self.wfile.write(data)

    def send_json(self, status, value):
        self.send_body(status, json.dumps(value, allow_nan=False), "application/json; charset=utf-8")

    def local_host(self):
        port = self.server.server_address[1]
        return self.headers.get("Host") in (f"127.0.0.1:{port}", f"localhost:{port}")

    def do_GET(self):
        if not self.local_host():
            self.send_json(403, {"error": "Local access only"})
        elif self.path == "/":
            self.send_body(200, self.server.initial_html, "text/html; charset=utf-8")
        elif self.path == "/sample.json":
            self.send_json(200, sample_sequence())
        else:
            self.send_json(404, {"error": "Not found"})

    def do_POST(self):
        if not self.local_host():
            self.send_json(403, {"error": "Local access only"})
            return
        origin = self.headers.get("Origin")
        if origin is not None and origin != "http://" + self.headers.get("Host", ""):
            self.send_json(403, {"error": "Cross-origin requests are not allowed"})
            return
        if self.path != "/api/track":
            self.send_json(404, {"error": "Not found"})
            return
        try:
            if self.headers.get_content_type() != "application/json":
                raise ValueError("Content-Type must be application/json")
            length = int(self.headers.get("Content-Length", "0"))
            if not 0 < length <= MAX_BYTES:
                self.send_json(413, {"error": "Request body is empty or too large"})
                return
            options = json.loads(self.rfile.read(length))
            with self.server.processing_lock:
                result = analyze(options)
            self.send_json(200, result)
        except (ValueError, UnicodeError, OverflowError, RecursionError) as exc:
            self.send_json(400, {"error": str(exc)})

    def log_message(self, format, *args):
        pass


def read_text(path):
    with path.open("rb") as handle:
        data = handle.read(MAX_BYTES + 1)
    if len(data) > MAX_BYTES:
        raise ValueError("Input file exceeds 8 MB")
    return data.decode("utf-8-sig")


def read_sequence(path):
    return json.loads(read_text(path))


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    sub = parser.add_subparsers(dest="command", required=True)
    serve = sub.add_parser("serve", help="Start the local interactive studio")
    serve.add_argument("--port", type=int, default=8766)
    export = sub.add_parser("export", help="Create a standalone offline HTML demo")
    export.add_argument("--out", type=Path, required=True)
    inputs = export.add_mutually_exclusive_group()
    inputs.add_argument("--input", type=Path, help="JSON sequence of external detections")
    inputs.add_argument("--mot", type=Path, help="MOTChallenge sequence directory containing seqinfo.ini and det/det.txt")
    export.add_argument("--start-frame", type=int, default=1, help="First MOTChallenge frame to import")
    export.add_argument("--max-frames", type=int, default=MAX_FRAMES, help="Maximum MOTChallenge frames to import")
    export.add_argument("--unscored-confidence", type=float, help="Confidence assigned to MOTChallenge detections scored -1")
    sample = sub.add_parser("sample", help="Write an example detection sequence")
    sample.add_argument("--out", type=Path, required=True)
    args = parser.parse_args(argv)
    try:
        if args.command == "serve":
            if not 1 <= args.port <= 65535:
                raise ValueError("Port must be between 1 and 65535")
            with ThreadingHTTPServer(("127.0.0.1", args.port), StudioHandler) as server:
                server.processing_lock = threading.Lock()
                server.initial_html = render_html([analyze({})], live=True)
                print(f"Drone Tracking Studio: http://127.0.0.1:{args.port}", flush=True)
                try:
                    server.serve_forever()
                except KeyboardInterrupt:
                    pass
        else:
            if args.command == "sample":
                content = json.dumps(sample_sequence(), allow_nan=False)
            else:
                if args.mot:
                    mot = {
                        "seqinfo": read_text(args.mot / "seqinfo.ini"),
                        "detections": read_text(args.mot / "det" / "det.txt"),
                        "start_frame": args.start_frame,
                        "max_frames": args.max_frames,
                    }
                    gt = args.mot / "gt" / "gt.txt"
                    if gt.exists():
                        mot["ground_truth"] = read_text(gt)
                    if args.unscored_confidence is not None:
                        mot["unscored_confidence"] = args.unscored_confidence
                    replays = [analyze({"mot": mot})]
                elif args.input:
                    replays = [analyze({"sequence": read_sequence(args.input)})]
                else:
                    order = ["crossing_reid_stress", "nominal_patrol", "degraded_clutter_occlusion", "dense_swarm_stress"]
                    replays = [analyze({"scenario": name}) for name in order]
                content = render_html(replays)
            args.out.parent.mkdir(parents=True, exist_ok=True)
            args.out.write_text(content, encoding="utf-8")
            print(f"Wrote {args.out}")
    except (ValueError, OSError, UnicodeError, RecursionError) as exc:
        print(f"error: {exc}", file=sys.stderr)
        return 2
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
