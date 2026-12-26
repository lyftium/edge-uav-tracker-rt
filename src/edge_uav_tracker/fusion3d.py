"""World-frame 3D multi-object tracking from camera, range, IMU and GNSS data."""
from __future__ import annotations

import argparse
import json
import math
import random
import sys
from dataclasses import dataclass, field
from pathlib import Path

from ._fusion.ekf import EkfConfig, JosephEkf6D
from ._fusion.linalg import invert_spd, matmul, transpose
from .hungarian import linear_sum_assignment
from .studio import integer, keys, number, read_text

DATA = Path(__file__).with_name("data") / "kitti-0000"
KITTI_ATTRIBUTION = (
    "KITTI Tracking Benchmark, Andreas Geiger, Philip Lenz and Raquel Urtasun. "
    "https://www.cvlibs.net/datasets/kitti/ — CC BY-NC-SA 3.0 "
    "https://creativecommons.org/licenses/by-nc-sa/3.0/"
)
MODES = {
    "fused": "Camera + range, motion compensated",
    "camera": "Camera only, motion compensated",
    "uncompensated": "Camera + range, no motion compensation",
}
SCENARIOS = {
    "normal": "All sensors",
    "camera_outage": "Camera interruption",
    "sensor_faults": "Range outliers and GNSS interruption",
}
HEIGHTS = {
    "Car": 1.5, "Van": 2.0, "Truck": 3.0, "Pedestrian": 1.7,
    "Person_sitting": 1.3, "Cyclist": 1.7, "Tram": 3.0, "Misc": 1.5,
}


def vec(value, n, name, low=-100000, high=100000):
    if not isinstance(value, (list, tuple)) or len(value) != n:
        raise ValueError(f"{name} must contain {n} numbers")
    return [number(v, name, low, high) for v in value]


def mv(a, x):
    return [sum(a[i][j] * x[j] for j in range(len(x))) for i in range(len(a))]


def add(a, b):
    return [x + y for x, y in zip(a, b)]


def sub(a, b):
    return [x - y for x, y in zip(a, b)]


def distance(a, b):
    return math.sqrt(sum((x - y) ** 2 for x, y in zip(a, b)))


def rotation(roll, pitch, yaw):
    cr, sr = math.cos(roll), math.sin(roll)
    cp, sp = math.cos(pitch), math.sin(pitch)
    cy, sy = math.cos(yaw), math.sin(yaw)
    rx = [[1, 0, 0], [0, cr, -sr], [0, sr, cr]]
    ry = [[cp, 0, sp], [0, 1, 0], [-sp, 0, cp]]
    rz = [[cy, -sy, 0], [sy, cy, 0], [0, 0, 1]]
    return matmul(matmul(rz, ry), rx)


def homogeneous(values):
    return [list(values[i:i + 4]) for i in range(0, 12, 4)] + [[0, 0, 0, 1]]


def parse_float(value):
    try:
        result = float(value)
    except (TypeError, ValueError, OverflowError) as exc:
        raise ValueError("Invalid numeric value in recording") from exc
    if not math.isfinite(result):
        raise ValueError("Recording contains a non-finite value")
    return result


def project(p, point):
    x, y, z = mv([p[0:4], p[4:8], p[8:12]], list(point) + [1.0])
    if z <= 0.1:
        return None
    return [x / z, y / z]


def backproject(p, u, v, depth):
    # KITTI rectified projection can include a forward offset in the last row:
    # P = [[fx,0,cx,tx],[0,fy,cy,ty],[0,0,1,tz]].
    projected_depth = depth + p[11]
    return [
        (u * projected_depth - p[2] * depth - p[3]) / p[0],
        (v * projected_depth - p[6] * depth - p[7]) / p[5],
        depth,
    ]


def load_kitti(directory=DATA, start=0, max_frames=154):
    """Read a flat directory containing labels.txt, calib.txt and oxts.txt."""
    directory = Path(directory)
    paths = [directory / n for n in ("labels.txt", "calib.txt", "oxts.txt")]
    return _load_kitti(paths, directory.name, start, max_frames)


def load_kitti_sequence(root, sequence, start=0, max_frames=154):
    if len(sequence) != 4 or not sequence.isascii() or not sequence.isdigit():
        raise ValueError("KITTI sequence must be a four-digit number")
    root = Path(root)
    paths = [root / folder / f"{sequence}.txt" for folder in ("label_02", "calib", "oxts")]
    return _load_kitti(paths, f"KITTI {sequence}", start, max_frames)


def _load_kitti(paths, sequence, start, max_frames):
    labels, calib_text, oxts_text = [read_text(p) for p in paths]
    calib = {}
    for line in calib_text.splitlines():
        if not line.strip():
            continue
        parts = line.replace(":", " ").split()
        calib[parts[0]] = [parse_float(v) for v in parts[1:]]
    for name, size in (("P2", 12), ("R_rect", 9), ("Tr_velo_cam", 12), ("Tr_imu_velo", 12)):
        if len(calib.get(name, [])) != size:
            raise ValueError(f"Calibration requires {name} with {size} values")
    r = calib["R_rect"]
    rect = [r[0:3] + [0], r[3:6] + [0], r[6:9] + [0], [0, 0, 0, 1]]
    cam_imu = matmul(rect, matmul(homogeneous(calib["Tr_velo_cam"]), homogeneous(calib["Tr_imu_velo"])))
    imu_cam_r = transpose([row[:3] for row in cam_imu[:3]])
    imu_cam_t = mv(imu_cam_r, [-cam_imu[i][3] for i in range(3)])

    packets = []
    for line in oxts_text.splitlines():
        if line.strip():
            values = [parse_float(v) for v in line.split()]
            if len(values) != 30:
                raise ValueError("Each OXTS row must contain 30 values")
            packets.append(values)
    if not packets:
        raise ValueError("OXTS recording is empty")
    start = integer(start, "start", 0, len(packets) - 1)
    count = min(integer(max_frames, "max_frames", 1, 300), len(packets) - start)
    selected = packets[start:start + count]

    er = 6378137.0
    scale = math.cos(math.radians(selected[0][0]))

    def mercator(p):
        if not -89 < p[0] < 89:
            raise ValueError("Invalid latitude")
        return [
            scale * p[1] * math.pi * er / 180,
            scale * er * math.log(math.tan((90 + p[0]) * math.pi / 360)),
            p[2],
        ]

    origin = mercator(selected[0])
    frames = []
    for p in selected:
        world_imu_r = rotation(p[3], p[4], p[5])
        world_cam_r = matmul(world_imu_r, imu_cam_r)
        position = add(sub(mercator(p), origin), mv(world_imu_r, imu_cam_t))
        # af, al, au: forward, left and upward acceleration parallel to the earth.
        cy, sy = math.cos(p[5]), math.sin(p[5])
        acceleration = [cy * p[14] - sy * p[15], sy * p[14] + cy * p[15], p[16]]
        frames.append({
            "observer": {
                "position": position,
                "rotation": world_cam_r,
                "velocity": [p[7], p[6], p[10]],
                "acceleration": acceleration,
            },
            "reference": [],
        })

    p2 = calib["P2"]
    for line_no, line in enumerate(labels.splitlines(), 1):
        if not line.strip():
            continue
        row = line.split()
        if len(row) not in (17, 18):
            raise ValueError(f"KITTI label line {line_no}: expected 17 or 18 fields")
        frame = integer(parse_float(row[0]), "frame", 0, 10_000_000)
        if not start <= frame < start + count or row[2] == "DontCare":
            continue
        if row[2] not in HEIGHTS:
            raise ValueError(f"Unknown KITTI object class: {row[2]}")
        oid = integer(parse_float(row[1]), "object id", 0, 2**31 - 1)
        height = parse_float(row[10])
        center = [parse_float(v) for v in row[13:16]]
        center[1] -= height / 2
        if center[2] <= 0.5:
            continue
        frames[frame - start]["reference"].append({
            "id": oid, "position": center, "height": height, "class": row[2],
        })

    data = {
        "title": "KITTI 0000 — recorded road sequence" if directory_is_bundled(paths) else sequence,
        "description": (
            "Recorded KITTI road-vehicle sequence: human 3D annotations, camera calibration "
            "and GPS/IMU poses at 10 Hz. Camera and range measurements are simulated from "
            "the annotations with added noise. This is not an aerial recording or a detector evaluation."
        ),
        "attribution": KITTI_ATTRIBUTION,
        "fps": 10,
        "width": 1242,
        "height": 375,
        "projection": p2,
        "frames": frames,
    }
    validate(data)
    return data


def directory_is_bundled(paths):
    return paths[0].resolve() == (DATA / "labels.txt").resolve()


def synthetic():
    """A moving aerial observer looking horizontally across a simulated scene."""
    frames = []
    fps = 10
    # Camera axes in ENU: right = south, down = down, forward = east.
    base = [[0, 0, 1], [-1, 0, 0], [0, -1, 0]]
    for i in range(120):
        t = i / fps
        yaw = 0.12 * math.sin(t * 0.5)
        r = matmul(rotation(0, 0, yaw), base)
        observer = [1.5 * t, 2.0 * math.sin(t * 0.4), 8.0]
        objects = []
        for j in range(5):
            world = [
                24 + 5 * j + 0.7 * t,
                -9 + 4.5 * j + (1.3 if j % 2 else -1.1) * t,
                1.0 + 0.3 * j,
            ]
            camera = mv(transpose(r), sub(world, observer))
            objects.append({"id": j, "position": camera, "height": 1.5, "class": "Car"})
        frames.append({
            "observer": {
                "position": observer,
                "rotation": r,
                "velocity": [1.5, 0.8 * math.cos(t * 0.4), 0],
                "acceleration": [0, -0.32 * math.sin(t * 0.4), 0],
            },
            "reference": objects,
        })
    return {
        "title": "Synthetic aerial observer",
        "description": "Fully synthetic scene viewed by a moving aerial observer. All measurements are simulated.",
        "attribution": "",
        "fps": fps,
        "width": 1280,
        "height": 720,
        "projection": [800, 0, 640, 0, 0, 800, 300, 0, 0, 0, 1, 0],
        "frames": frames,
    }


def validate(data):
    required = ("title", "description", "attribution", "fps", "width", "height", "projection", "frames")
    keys(data, required, required, "3D recording")
    for name in ("title", "description", "attribution"):
        if not isinstance(data[name], str) or len(data[name]) > 2000:
            raise ValueError(f"{name} must be text of at most 2000 characters")
    number(data["fps"], "fps", 1, 120)
    number(data["width"], "width", 16, 8192)
    number(data["height"], "height", 16, 8192)
    p = vec(data["projection"], 12, "projection")
    if p[0] <= 0 or p[5] <= 0 or any(abs(p[i]) > 1e-8 for i in (1, 4, 8, 9)) or abs(p[11]) > 0.1 or abs(p[10] - 1) > 1e-8:
        raise ValueError("projection must be a rectified pinhole projection matrix")
    frames = data["frames"]
    if not isinstance(frames, list) or not 1 <= len(frames) <= 300:
        raise ValueError("frames must contain between 1 and 300 frames")
    external = None
    for i, f in enumerate(frames):
        keys(f, ("observer", "reference", "camera", "range"), ("observer",), f"Frame {i}")
        is_external = "camera" in f or "range" in f
        if external is None:
            external = is_external
        if external != is_external:
            raise ValueError("Use either reference-generated or external measurements for the whole recording")
        if external and not ("camera" in f and "range" in f):
            raise ValueError("External measurement frames require both camera and range lists")
        o = f["observer"]
        fields = ("position", "rotation", "velocity", "acceleration")
        keys(o, fields, fields, "observer")
        for name in ("position", "velocity", "acceleration"):
            vec(o[name], 3, name)
        rot = o["rotation"]
        if not isinstance(rot, list) or len(rot) != 3:
            raise ValueError("rotation must be a 3x3 matrix")
        rot = [vec(row, 3, "rotation", -1.01, 1.01) for row in rot]
        product = matmul(transpose(rot), rot)
        det = (
            rot[0][0] * (rot[1][1] * rot[2][2] - rot[1][2] * rot[2][1])
            - rot[0][1] * (rot[1][0] * rot[2][2] - rot[1][2] * rot[2][0])
            + rot[0][2] * (rot[1][0] * rot[2][1] - rot[1][1] * rot[2][0])
        )
        if abs(det - 1) > 0.01 or any(abs(product[a][b] - (a == b)) > 0.01 for a in range(3) for b in range(3)):
            raise ValueError("rotation must be orthonormal with determinant 1")
        for name in ("reference", "camera", "range"):
            items = f.get(name, [])
            if not isinstance(items, list) or len(items) > 40:
                raise ValueError(f"{name} must be a list with at most 40 objects per frame")
        seen = set()
        for obj in f.get("reference", []):
            fields = ("id", "position", "height", "class")
            keys(obj, fields, fields, "reference")
            oid = integer(obj["id"], "reference id", 0, 2**31 - 1)
            if oid in seen:
                raise ValueError("Duplicate reference id")
            seen.add(oid)
            pos = vec(obj["position"], 3, "reference position")
            if pos[2] <= 0.1:
                raise ValueError("Reference objects must be in front of the camera")
            number(obj["height"], "height", 0.05, 100)
            if not isinstance(obj["class"], str) or obj["class"] not in HEIGHTS:
                raise ValueError("Unknown reference class")
        for obj in f.get("camera", []):
            keys(obj, ("u", "v", "depth"), ("u", "v", "depth"), "camera measurement")
            number(obj["u"], "u", -8192, 16384)
            number(obj["v"], "v", -8192, 16384)
            number(obj["depth"], "depth", 0.2, 1000)
        for obj in f.get("range", []):
            pos = vec(obj, 3, "range measurement")
            if pos[2] <= 0.1:
                raise ValueError("Range measurements must be in front of the camera")
    return data


def in_window(i, n, a=0.35, b=0.55):
    return int(n * a) <= i < int(n * b)


def estimate_observer(data, scenario="normal"):
    frames = data["frames"]
    dt = 1 / data["fps"]
    first = frames[0]["observer"]
    cfg = EkfConfig(q_accel=2.0, r_gnss_xy=0.04, r_gnss_z=0.04, use_chi2_gating=True)
    ekf = JosephEkf6D(list(first["position"]) + list(first["velocity"]), cfg)
    for i in range(6):
        ekf.P[i][i] = 0.01
    result = []
    for i, f in enumerate(frames):
        o = f["observer"]
        outage = scenario == "sensor_faults" and in_window(i, len(frames))
        if i:
            ekf.predict(tuple(frames[i - 1]["observer"]["acceleration"]), dt)
            if not outage:
                receipt = ekf.update_gnss(tuple(o["position"]))
                if not receipt.accepted:
                    # Reacquire after a prolonged outage if the innovation gate rejects GNSS.
                    ekf.x[:3] = list(o["position"])
                    for j in range(3):
                        for k in range(6):
                            ekf.P[j][k] = ekf.P[k][j] = 0.0
                        ekf.P[j][j] = 0.04
        result.append({
            "position": list(ekf.x[:3]),
            "rotation": o["rotation"],
            "gnss": not outage,
        })
    return result


def measurements(data, scenario="normal", seed=11):
    """Generate anonymous measurements; reference identities never reach the tracker."""
    rng = random.Random(seed)
    p = data["projection"]
    output = []
    n = len(data["frames"])
    for i, f in enumerate(data["frames"]):
        if "camera" in f:
            camera = [dict(c) for c in f["camera"]]
            ranges = [list(r) for r in f["range"]]
        else:
            camera, ranges = [], []
            for obj in f["reference"]:
                x, y, z = obj["position"]
                uv = project(p, [x, y, z])
                if uv is not None:
                    pixel_height = p[5] * obj["height"] / z
                    pixel_height = max(1.0, pixel_height + rng.gauss(0, 0.5))
                    # The replay assumes the object's height is known; only pixel geometry
                    # and that size prior are used to estimate monocular depth.
                    depth = p[5] * obj["height"] / pixel_height
                    depth *= math.exp(rng.gauss(0, 0.10))
                    if 0.2 <= depth <= 1000:
                        camera.append({
                            "u": uv[0] + rng.gauss(0, 2),
                            "v": uv[1] + rng.gauss(0, 2),
                            "depth": depth,
                        })
                ranges.append([v + rng.gauss(0, 0.35) for v in (x, y, z)])
            rng.shuffle(camera)
            rng.shuffle(ranges)
        if scenario == "camera_outage" and in_window(i, n):
            camera = []
        if scenario == "sensor_faults" and ranges and i % 4 == 0:
            ranges[0] = [ranges[0][0] + 12, ranges[0][1], ranges[0][2]]
        output.append({"camera": camera, "range": ranges})
    return output


@dataclass
class Track3D:
    id: int
    filter: JosephEkf6D
    hits: int = 1
    missed: int = 0
    sensors: list[str] = field(default_factory=list)


def position_update(ekf, name, position, covariance):
    h = [[float(i == j) for j in range(6)] for i in range(3)]
    return ekf._linear_update(name, list(position), h, covariance, 11.345)


def innovation(ekf, position, covariance):
    s = [[ekf.P[i][j] + covariance[i][j] for j in range(3)] for i in range(3)]
    delta = sub(position, ekf.x[:3])
    inv = invert_spd(s)
    return sum(delta[i] * sum(inv[i][j] * delta[j] for j in range(3)) for i in range(3))


def to_world(observer, point):
    return add(observer["position"], mv(observer["rotation"], point))


def to_camera(observer, point):
    return mv(transpose(observer["rotation"]), sub(point, observer["position"]))


def measurement_world(data, observer, sensor, value):
    p = data["projection"]
    if sensor == "camera":
        point = backproject(p, value["u"], value["v"], value["depth"])
        z = value["depth"]
        sd = max(0.6, 0.12 * z)
        lateral = max(0.15, 3.0 * z / p[0])
        # Propagate depth uncertainty along the camera ray.
        ray = [point[0] / z, point[1] / z, 1.0]
        cov = [[lateral ** 2 * (i == j) + sd ** 2 * ray[i] * ray[j]
                for j in range(3)] for i in range(3)]
    else:
        point = value
        cov = [[0.35 ** 2 * (i == j) for j in range(3)] for i in range(3)]
    r = observer["rotation"]
    return to_world(observer, point), matmul(matmul(r, cov), transpose(r))


def rounded(values):
    return [round(float(v), 3) for v in values]


def run_mode(data, observed, observers, mode):
    dt = 1 / data["fps"]
    tracks: list[Track3D] = []
    next_id = 1
    output = []
    squared = 0.0
    matches_total = reference_total = predicted_total = switches = rejected = 0
    previous = {}
    p = data["projection"]

    for i, f in enumerate(data["frames"]):
        observer = observers[i]
        if mode == "uncompensated":
            observer = observers[0]
        if i:
            for tr in tracks:
                tr.filter.predict((0.0, 0.0, 0.0), dt)
        for tr in tracks:
            tr.sensors = []

        sensors = ("camera",) if mode == "camera" else ("range", "camera")
        for sensor in sensors:
            values = [measurement_world(data, observer, sensor, v) for v in observed[i][sensor]]
            costs = []
            for tr in tracks:
                row = []
                for point, cov in values:
                    nis = innovation(tr.filter, point, cov)
                    row.append(nis if nis <= 11.345 else 1e6)
                costs.append(row)
            pairs = linear_sum_assignment(costs) if costs and values else []
            used = set()
            for ti, mi in pairs:
                if costs[ti][mi] >= 1e6:
                    continue
                tr = tracks[ti]
                point, cov = values[mi]
                receipt = position_update(tr.filter, sensor, point, cov)
                if receipt.accepted:
                    tr.sensors.append(sensor)
                    used.add(mi)
                else:
                    rejected += 1
            for mi, (point, cov) in enumerate(values):
                if mi in used:
                    continue
                # Do not create a second track when another sensor already updated
                # a compatible track in this frame.
                if any(
                    tr.sensors and sensor not in tr.sensors
                    and innovation(tr.filter, point, cov) <= 11.345
                    for tr in tracks
                ):
                    continue
                ekf = JosephEkf6D(list(point) + [0.0, 0.0, 0.0], EkfConfig(q_accel=4.0))
                for a in range(3):
                    for b in range(3):
                        ekf.P[a][b] = cov[a][b]
                    ekf.P[a + 3][a + 3] = 9.0
                tracks.append(Track3D(next_id, ekf, hits=1, missed=-1, sensors=[sensor]))
                next_id += 1

        for tr in tracks:
            if tr.missed == -1:
                tr.missed = 0
            elif tr.sensors:
                tr.hits += 1
                tr.missed = 0
            else:
                tr.missed += 1
        tracks = [tr for tr in tracks if tr.missed <= 10]
        visible = [tr for tr in tracks if tr.hits >= 2 and tr.missed <= 5]

        reference = [
            {"id": obj["id"], "position": to_world(f["observer"], obj["position"]), "class": obj["class"]}
            for obj in f.get("reference", [])
        ]
        costs = [
            [
                distance(ref["position"], tr.filter.x[:3])
                if distance(ref["position"], tr.filter.x[:3]) <= 3.0 else 1e6
                for tr in visible
            ]
            for ref in reference
        ]
        pairs = linear_sum_assignment(costs) if reference and visible else []
        for ri, ti in pairs:
            d = costs[ri][ti]
            if d >= 1e6:
                continue
            rid, tid = reference[ri]["id"], visible[ti].id
            if rid in previous and previous[rid] != tid:
                switches += 1
            previous[rid] = tid
            squared += d * d
            matches_total += 1
        reference_total += len(reference)
        predicted_total += len(visible)

        rendered = []
        for tr in visible:
            pos = tr.filter.x[:3]
            image = project(p, to_camera(observer, pos))
            rendered.append({
                "id": tr.id,
                "position": rounded(pos),
                "speed": round(math.sqrt(sum(v * v for v in tr.filter.x[3:])), 2),
                "uncertainty": round(math.sqrt(max(0.0, sum(tr.filter.P[j][j] for j in range(3)))), 3),
                "image": rounded(image) if image else None,
                "sensors": list(tr.sensors),
                "coasting": not tr.sensors,
            })
        output.append({
            "tracks": rendered,
            "reference": [
                {"id": obj["id"], "position": rounded(obj["position"]), "class": obj["class"]}
                for obj in reference
            ],
            "observer": rounded(observers[i]["position"]),
            "recorded_observer": rounded(f["observer"]["position"]),
            "gnss": observers[i]["gnss"],
            "camera_count": len(observed[i]["camera"]),
            "range_count": 0 if mode == "camera" else len(observed[i]["range"]),
        })

    metrics = None
    if reference_total:
        metrics = {
            "rmse_m": round(math.sqrt(squared / matches_total), 3) if matches_total else None,
            "recall": round(matches_total / reference_total, 4),
            "precision": round(matches_total / predicted_total, 4) if predicted_total else 0.0,
            "id_switches": switches,
            "matched": matches_total,
            "reference": reference_total,
        }
    return {"label": MODES[mode], "frames": output, "metrics": metrics}


def analyze(data, scenario="normal"):
    validate(data)
    if scenario not in SCENARIOS:
        raise ValueError("Unknown scenario")
    observers = estimate_observer(data, scenario)
    observed = measurements(data, scenario)
    errors = [
        distance(o["position"], f["observer"]["position"])
        for o, f in zip(observers, data["frames"])
    ]
    return {
        "title": data["title"],
        "description": data["description"],
        "attribution": data["attribution"],
        "scenario": SCENARIOS[scenario],
        "fps": data["fps"],
        "width": data["width"],
        "height": data["height"],
        "observer_rmse_m": round(math.sqrt(sum(e * e for e in errors) / len(errors)), 3),
        "modes": {mode: run_mode(data, observed, observers, mode) for mode in MODES},
    }


def render_html(replays, links=False):
    template = Path(__file__).with_name("fusion3d.html").read_text(encoding="utf-8")
    payload = json.dumps({"replays": replays, "links": links}, separators=(",", ":"), allow_nan=False)
    payload = payload.replace("&", "\\u0026").replace("<", "\\u003c").replace(">", "\\u003e")
    return template.replace("__FUSION_DATA__", payload)


def default_replays():
    recorded = load_kitti()
    replays = [analyze(recorded, scenario) for scenario in SCENARIOS]
    replays.append(analyze(synthetic(), "normal"))
    return replays


def build_site(out, replays=None):
    """Write a self-contained static site using only relative links."""
    from . import studio
    from ._fusion import explorer

    out = Path(out)
    replays = default_replays() if replays is None else replays
    pages = {
        "fusion": render_html(replays, links=True),
        "tracking": studio.render_html([
            studio.analyze({"scenario": name})
            for name in ("crossing_reid_stress", "nominal_patrol", "degraded_clutter_occlusion", "dense_swarm_stress")
        ]),
        "navigation": explorer.render_html([
            explorer.analyze({"scenario": name}) for name in explorer.SCENARIOS
        ]),
    }
    back = (
        '<nav style="padding:10px 22px;background:#0b1220;font:14px system-ui,sans-serif">'
        '<a style="color:#5eead4" href="../index.html">← All perception and navigation demos</a></nav>'
    )
    for name, content in pages.items():
        if name != "fusion":
            content = content.replace("<body>", "<body>" + back, 1)
        folder = out / name
        folder.mkdir(parents=True, exist_ok=True)
        if name == "tracking":
            content = content.replace('href="/sample.json"', 'href="./sample.json"')
            (folder / "sample.json").write_text(
                json.dumps(studio.sample_sequence(), separators=(",", ":"), allow_nan=False),
                encoding="utf-8",
            )
        elif name == "navigation":
            content = content.replace('href="/sample.csv"', 'href="./sample.csv"')
            (folder / "sample.csv").write_text(
                explorer.export_csv(explorer.synthetic_flight({"scenario": "spoofing"})),
                encoding="utf-8",
            )
        (folder / "index.html").write_text(content, encoding="utf-8")
    landing = """<!doctype html>
<html lang="en"><head><meta charset="utf-8">
<meta name="viewport" content="width=device-width,initial-scale=1">
<title>Drone Perception and Navigation</title>
<style>
body{margin:0;background:#0b1220;color:#e5edf8;font:17px/1.6 system-ui,sans-serif}
main{max-width:1000px;margin:auto;padding:48px 22px}h1{font-size:clamp(30px,5vw,48px);line-height:1.15}
p{color:#b8c6da}.grid{display:grid;grid-template-columns:repeat(auto-fit,minmax(250px,1fr));gap:18px;margin-top:32px}
a{display:block;padding:24px;background:#142137;border:1px solid #2b3e59;border-radius:14px;color:#e5edf8;text-decoration:none}
a:hover,a:focus{border-color:#5eead4}h2{margin:0 0 10px;color:#5eead4;font-size:22px}
footer{margin-top:32px;color:#b8c6da;font-size:14px}
</style></head><body><main>
<h1>Drone Perception and Navigation</h1>
<p>Interactive replays of multi-object tracking and sensor fusion. Everything runs in your browser; no installation is required.</p>
<div class="grid">
<a href="./fusion/index.html"><h2>3D tracking with sensor fusion</h2><p>Follow objects in world coordinates using camera measurements and the observer's motion. Includes a recorded KITTI sequence and simulated sensor interruptions.</p></a>
<a href="./tracking/index.html"><h2>Drone Tracking Studio</h2><p>Compare appearance-assisted and motion-only tracking, draw monitoring areas, and inspect object identities.</p></a>
<a href="./navigation/index.html"><h2>Flight Navigation Explorer</h2><p>Explore how inertial, altitude, optical-flow and GNSS measurements are combined when navigation sensors become unreliable.</p></a>
</div>
<footer>These pages are precomputed interactive replays. Each demo identifies its data sources and limitations.</footer>
</main></body></html>
"""
    (out / "index.html").write_text(landing, encoding="utf-8")
    (out / "KITTI-NOTICE.txt").write_text(
        KITTI_ATTRIBUTION + "\nDerived KITTI replay data is provided under the same license.\n",
        encoding="utf-8",
    )
    (out / "LICENSE").write_text(
        Path(__file__).with_name("_fusion").joinpath("LICENSE").read_text(encoding="utf-8"),
        encoding="utf-8",
    )


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    subparsers = parser.add_subparsers(dest="command", required=True)
    export = subparsers.add_parser("export", help="Export a standalone 3D tracking replay")
    site = subparsers.add_parser("site", help="Build a static site with all three perception and navigation demos")
    convert = subparsers.add_parser("convert", help="Convert a KITTI recording to the JSON input format")
    for command in (export, site, convert):
        command.add_argument("--out", type=Path, required=True)
        source = command.add_mutually_exclusive_group()
        source.add_argument("--kitti", type=Path, help="KITTI training directory containing label_02, calib and oxts")
        if command is not convert:
            source.add_argument("--input", type=Path, help="JSON 3D recording")
        command.add_argument("--sequence", default="0000", help="Four-digit KITTI sequence")
        command.add_argument("--start", type=int, default=0, help="First KITTI frame, numbered from 0")
        command.add_argument("--max-frames", type=int, default=154)
    args = parser.parse_args(argv)
    try:
        data = None
        if args.kitti:
            data = load_kitti_sequence(args.kitti, args.sequence, args.start, args.max_frames)
        elif getattr(args, "input", None):
            data = validate(json.loads(read_text(args.input)))
        elif args.command == "convert" or args.start != 0 or args.max_frames != 154 or args.sequence != "0000":
            if args.sequence != "0000":
                raise ValueError("Only sequence 0000 is bundled; use --kitti for another sequence")
            data = load_kitti(DATA, args.start, args.max_frames)
        if args.command == "convert":
            args.out.parent.mkdir(parents=True, exist_ok=True)
            args.out.write_text(json.dumps(data, allow_nan=False), encoding="utf-8")
        else:
            replays = [analyze(data, s) for s in SCENARIOS] if data is not None else default_replays()
            if args.command == "site":
                build_site(args.out, replays)
            else:
                args.out.parent.mkdir(parents=True, exist_ok=True)
                args.out.write_text(render_html(replays), encoding="utf-8")
        print(f"Wrote {args.out}")
    except (ValueError, OSError, UnicodeError, RecursionError, OverflowError) as exc:
        print(f"error: {exc}", file=sys.stderr)
        return 2
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
