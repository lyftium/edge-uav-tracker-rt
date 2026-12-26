"""Interactive flight navigation explorer for synthetic and user-supplied sensor logs."""

from __future__ import annotations

import argparse
import csv
import io
import json
import math
import sys
from dataclasses import replace
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path

from .ekf import EkfConfig, JosephEkf6D
from .simulator import FlightStep, ScenarioConfig, generate_flight

MAX_BYTES = 2_000_000
MAX_STEPS = 2000
REQUIRED = ("dt", "ax", "ay", "az")
OPTIONAL = (
    "baro_z", "optflow_vx", "optflow_vy",
    "gnss_x", "gnss_y", "gnss_z",
    "truth_x", "truth_y", "truth_z",
)
COLUMNS = REQUIRED + OPTIONAL
SCENARIOS = {
    "nominal": "Nominal flight",
    "spoofing": "GNSS spoofing",
    "outage": "GNSS outage",
    "maneuver": "Aggressive maneuver with spoofing",
}


def _number(value, name: str, low: float = -1e6, high: float = 1e6) -> float:
    if isinstance(value, bool):
        raise ValueError(f"{name} must be a number")
    try:
        result = float(value)
    except (TypeError, ValueError, OverflowError) as exc:
        raise ValueError(f"{name} must be a number") from exc
    if not math.isfinite(result) or not low <= result <= high:
        raise ValueError(f"{name} must be finite and between {low:g} and {high:g}")
    return result


def _integer(value, name: str, low: int, high: int) -> int:
    result = _number(value, name, low, high)
    if not result.is_integer():
        raise ValueError(f"{name} must be an integer")
    return int(result)


def synthetic_flight(options: dict) -> list[FlightStep]:
    scenario = options.get("scenario", "spoofing")
    if not isinstance(scenario, str) or scenario not in SCENARIOS:
        raise ValueError("Unknown scenario")
    seed = _integer(options.get("seed", 42), "seed", 0, 2**31 - 1)
    severity = _number(options.get("severity", 35), "severity", 0, 100)
    probability = _number(options.get("probability", 0.25), "probability", 0, 0.8)
    cfg = ScenarioConfig(name=scenario, seed=seed)
    if scenario in ("spoofing", "maneuver"):
        cfg = replace(
            cfg,
            gnss_spoof_prob=probability,
            gnss_spoof_jump_m=severity,
            aggressive_maneuver=scenario == "maneuver",
        )
    elif scenario == "outage":
        start = _number(options.get("outage_start", 12), "outage_start", 0, 39)
        end = _number(options.get("outage_end", 28), "outage_end", 1, 40)
        if end <= start:
            raise ValueError("Outage end must be after outage start")
        cfg = replace(cfg, gnss_blackout_window=(start, end))
    return generate_flight(cfg)


def export_csv(flight: list[FlightStep]) -> str:
    out = io.StringIO(newline="")
    writer = csv.DictWriter(out, fieldnames=COLUMNS, lineterminator="\n")
    writer.writeheader()
    for st in flight:
        row = dict(zip(REQUIRED, (st.dt, *st.imu_accel)))
        if st.baro_z is not None:
            row["baro_z"] = st.baro_z
        if st.optflow_vxy is not None:
            row.update(zip(("optflow_vx", "optflow_vy"), st.optflow_vxy))
        if st.gnss_xyz is not None:
            row.update(zip(("gnss_x", "gnss_y", "gnss_z"), st.gnss_xyz))
        row.update(zip(("truth_x", "truth_y", "truth_z"), st.true_state[:3]))
        writer.writerow(row)
    return out.getvalue()


def parse_csv(text: str) -> list[dict]:
    if not isinstance(text, str):
        raise ValueError("CSV input must be text")
    if len(text.encode("utf-8")) > MAX_BYTES:
        raise ValueError("CSV input exceeds 2 MB")
    reader = csv.DictReader(io.StringIO(text.lstrip("\ufeff")))
    fields = reader.fieldnames
    if not fields:
        raise ValueError("CSV header is missing")
    if len(fields) != len(set(fields)):
        raise ValueError("CSV contains duplicate column names")
    missing = set(REQUIRED) - set(fields)
    unknown = set(fields) - set(COLUMNS)
    if missing:
        raise ValueError("Missing CSV columns: " + ", ".join(sorted(missing)))
    if unknown:
        raise ValueError("Unknown CSV columns: " + ", ".join(sorted(unknown)))

    rows = []
    for row in reader:
        line = reader.line_num
        if len(rows) >= MAX_STEPS:
            raise ValueError(f"CSV exceeds {MAX_STEPS} rows")
        if None in row or any(v is None for v in row.values()):
            raise ValueError(f"Line {line}: wrong number of fields")
        parsed = {}
        for name in COLUMNS:
            raw = row.get(name, "").strip()
            if not raw:
                if name in REQUIRED:
                    raise ValueError(f"Line {line}: {name} is required")
                parsed[name] = None
            else:
                parsed[name] = _number(raw, f"Line {line}: {name}")
        if not 0.001 <= parsed["dt"] <= 1.0:
            raise ValueError(f"Line {line}: dt must be between 0.001 and 1 second")
        for group in (
            ("optflow_vx", "optflow_vy"),
            ("gnss_x", "gnss_y", "gnss_z"),
            ("truth_x", "truth_y", "truth_z"),
        ):
            present = [parsed[k] is not None for k in group]
            if any(present) and not all(present):
                raise ValueError(f"Line {line}: provide all or none of {', '.join(group)}")
        rows.append({
            "dt": parsed["dt"],
            "imu": tuple(parsed[k] for k in ("ax", "ay", "az")),
            "baro": parsed["baro_z"],
            "optflow": _group(parsed, ("optflow_vx", "optflow_vy")),
            "gnss": _group(parsed, ("gnss_x", "gnss_y", "gnss_z")),
            "truth": _group(parsed, ("truth_x", "truth_y", "truth_z")),
        })
    if not rows:
        raise ValueError("CSV contains no sensor samples")
    return rows


def _group(row: dict, names: tuple[str, ...]):
    if row[names[0]] is None:
        return None
    return tuple(row[k] for k in names)


def _round(values):
    return [round(float(v), 4) for v in values]


def analyze(options: dict) -> dict:
    if not isinstance(options, dict):
        raise ValueError("Request must be a JSON object")
    allowed = {
        "scenario", "seed", "severity", "probability",
        "outage_start", "outage_end", "csv", "initial_state",
    }
    unknown = set(options) - allowed
    if unknown:
        raise ValueError("Unknown options: " + ", ".join(sorted(unknown)))

    if "csv" in options:
        rows = parse_csv(options["csv"])
        initial = options.get("initial_state")
        if not isinstance(initial, list) or len(initial) != 6:
            raise ValueError("CSV replay requires initial_state with six values: px, py, pz, vx, vy, vz")
        initial = [_number(v, "initial_state") for v in initial]
        title = "Uploaded sensor log"
        source = "user_csv"
    else:
        if "initial_state" in options:
            raise ValueError("initial_state is only supported for CSV replay")
        flight = synthetic_flight(options)
        rows = [
            {
                "dt": s.dt,
                "imu": s.imu_accel,
                "baro": s.baro_z,
                "optflow": s.optflow_vxy,
                "gnss": s.gnss_xyz,
                "truth": s.true_state[:3],
            }
            for s in flight
        ]
        initial = [0.0, 0.0, 120.0, 12.0, 0.0, 0.0]
        title = SCENARIOS[options.get("scenario", "spoofing")]
        source = "synthetic"

    protected = JosephEkf6D(initial, EkfConfig(use_chi2_gating=True))
    baseline = JosephEkf6D(initial, EkfConfig(use_chi2_gating=False))
    frames, events = [], []
    t = 0.0
    last_gnss = None
    counts = {"gnss_received": 0, "gnss_rejected": 0, "other_rejected": 0}
    errors = {"protected": [], "baseline": []}

    for index, row in enumerate(rows):
        t += row["dt"]
        gnss_status = None
        for label, filt in (("protected", protected), ("baseline", baseline)):
            filt.predict(row["imu"], row["dt"])
            updates = []
            if row["baro"] is not None:
                updates.append(filt.update_baro(row["baro"]))
            if row["optflow"] is not None:
                updates.append(filt.update_optflow(row["optflow"]))
            if row["gnss"] is not None:
                updates.append(filt.update_gnss(row["gnss"]))
            if label == "protected":
                for receipt in updates:
                    nis = round(receipt.nis, 4) if math.isfinite(receipt.nis) else None
                    if receipt.sensor == "gnss":
                        counts["gnss_received"] += 1
                        gnss_status = "accepted" if receipt.accepted else "rejected"
                        if receipt.accepted:
                            last_gnss = t
                        else:
                            counts["gnss_rejected"] += 1
                    elif not receipt.accepted:
                        counts["other_rejected"] += 1
                    if not receipt.accepted:
                        events.append({
                            "index": index,
                            "t": round(t, 4),
                            "sensor": receipt.sensor,
                            "nis": nis,
                            "gate": receipt.gate,
                        })

        if last_gnss is not None and t - last_gnss <= 1.0 + 1e-9:
            status = "GNSS aided"
        else:
            status = "GNSS unavailable"

        frame = {
            "t": round(t, 4),
            "protected": _round(protected.x[:3]),
            "baseline": _round(baseline.x[:3]),
            "truth": _round(row["truth"]) if row["truth"] is not None else None,
            "gnss": _round(row["gnss"]) if row["gnss"] is not None else None,
            "gnss_status": gnss_status,
            "status": status,
            "uncertainty": round(
                math.sqrt(max(0.0, sum(protected.P[i][i] for i in range(3)))), 4
            ),
        }
        for label, filt in (("protected", protected), ("baseline", baseline)):
            if any(not math.isfinite(v) for v in filt.x):
                raise ValueError("Filter diverged on the supplied sensor log")
            error = None
            if row["truth"] is not None:
                error = math.sqrt(sum((filt.x[i] - row["truth"][i]) ** 2 for i in range(3)))
                errors[label].append(error * error)
            frame[label + "_error"] = round(error, 4) if error is not None else None
        frames.append(frame)

    metrics = dict(counts)
    for label in errors:
        values = errors[label]
        metrics[label + "_rmse_m"] = (
            round(math.sqrt(sum(values) / len(values)), 4) if values else None
        )
    metrics["reference_samples"] = len(errors["protected"])
    return {
        "title": title,
        "source": source,
        "frames": frames,
        "events": events,
        "metrics": metrics,
    }


def render_html(replays: list[dict], live: bool = False) -> str:
    template = Path(__file__).with_name("explorer.html").read_text(encoding="utf-8")
    payload = json.dumps(
        {"replays": replays, "live": live},
        allow_nan=False,
        separators=(",", ":"),
    )
    payload = (
        payload.replace("&", "\\u0026")
        .replace("<", "\\u003c")
        .replace(">", "\\u003e")
    )
    return template.replace("__EXPLORER_DATA__", payload)


class ExplorerHandler(BaseHTTPRequestHandler):
    server_version = "NavigationExplorer"

    def _send(self, status: int, body: str, content_type: str) -> None:
        data = body.encode("utf-8")
        self.send_response(status)
        self.send_header("Content-Type", content_type)
        self.send_header("Content-Length", str(len(data)))
        self.send_header("Cache-Control", "no-store")
        self.send_header("X-Content-Type-Options", "nosniff")
        self.end_headers()
        self.wfile.write(data)

    def _json(self, status: int, value) -> None:
        self._send(status, json.dumps(value, allow_nan=False), "application/json; charset=utf-8")

    def _local_host(self) -> bool:
        port = self.server.server_address[1]
        return self.headers.get("Host") in (f"127.0.0.1:{port}", f"localhost:{port}")

    def do_GET(self) -> None:
        if not self._local_host():
            self._json(403, {"error": "Local access only"})
        elif self.path == "/":
            self._send(200, self.server.initial_html, "text/html; charset=utf-8")
        elif self.path == "/sample.csv":
            self._send(
                200,
                export_csv(synthetic_flight({"scenario": "spoofing"})),
                "text/csv; charset=utf-8",
            )
        else:
            self._json(404, {"error": "Not found"})

    def do_POST(self) -> None:
        if not self._local_host():
            self._json(403, {"error": "Local access only"})
            return
        origin = self.headers.get("Origin")
        if origin is not None and origin != "http://" + self.headers.get("Host", ""):
            self._json(403, {"error": "Cross-origin requests are not allowed"})
            return
        if self.path != "/api/analyze":
            self._json(404, {"error": "Not found"})
            return
        try:
            if self.headers.get_content_type() != "application/json":
                raise ValueError("Content-Type must be application/json")
            length = int(self.headers.get("Content-Length", "0"))
            if not 0 < length <= MAX_BYTES * 2:
                self._json(413, {"error": "Request body is empty or too large"})
                return
            options = json.loads(self.rfile.read(length))
            self._json(200, analyze(options))
        except (ValueError, UnicodeError, OverflowError) as exc:
            self._json(400, {"error": str(exc)})

    def log_message(self, format, *args) -> None:
        pass


def _read_limited(path: Path) -> str:
    with path.open("rb") as handle:
        data = handle.read(MAX_BYTES + 1)
    if len(data) > MAX_BYTES:
        raise ValueError("CSV input exceeds 2 MB")
    return data.decode("utf-8-sig")


def main(argv=None) -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    sub = parser.add_subparsers(dest="command", required=True)
    serve = sub.add_parser("serve", help="Start the local interactive explorer")
    serve.add_argument("--port", type=int, default=8765)

    export = sub.add_parser("export", help="Create a standalone offline HTML replay")
    export.add_argument("--out", type=Path, required=True)
    export.add_argument("--csv", type=Path, help="Replay a user-supplied sensor log")
    export.add_argument("--initial", type=float, nargs=6, metavar=("PX", "PY", "PZ", "VX", "VY", "VZ"))

    sample = sub.add_parser("sample", help="Write an example CSV sensor log")
    sample.add_argument("--out", type=Path, required=True)
    args = parser.parse_args(argv)

    try:
        if args.command == "sample":
            args.out.parent.mkdir(parents=True, exist_ok=True)
            args.out.write_text(export_csv(synthetic_flight({})), encoding="utf-8")
            print(f"Wrote {args.out}")
        elif args.command == "export":
            if args.csv:
                replay = analyze({"csv": _read_limited(args.csv), "initial_state": args.initial})
                replays = [replay]
            else:
                if args.initial is not None:
                    raise ValueError("--initial requires --csv")
                replays = [analyze({"scenario": name}) for name in SCENARIOS]
            args.out.parent.mkdir(parents=True, exist_ok=True)
            args.out.write_text(render_html(replays), encoding="utf-8")
            print(f"Wrote {args.out}")
        else:
            if not 1 <= args.port <= 65535:
                raise ValueError("Port must be between 1 and 65535")
            with ThreadingHTTPServer(("127.0.0.1", args.port), ExplorerHandler) as server:
                server.initial_html = render_html([analyze({})], live=True)
                print(f"Navigation Explorer: http://127.0.0.1:{args.port}", flush=True)
                try:
                    server.serve_forever()
                except KeyboardInterrupt:
                    pass
    except (ValueError, OSError, UnicodeError) as exc:
        print(f"error: {exc}", file=sys.stderr)
        return 2
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
