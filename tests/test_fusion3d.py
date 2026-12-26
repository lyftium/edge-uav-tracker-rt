import copy
import json
import math
import re

import pytest

from edge_uav_tracker import fusion3d as f


def short_recording(n=12):
    data = f.synthetic()
    data["frames"] = data["frames"][:n]
    return data


def test_projection_round_trip():
    data = f.load_kitti(max_frames=2)
    p = data["projection"]
    point = [2.0, -0.5, 15.0]
    u, v = f.project(p, point)
    assert f.backproject(p, u, v, point[2]) == pytest.approx(point)
    assert f.project(p, [0, 0, -1]) is None


def test_recorded_kitti_sequence():
    data = f.load_kitti()
    assert len(data["frames"]) == 154
    assert data["fps"] == 10
    assert "CC BY-NC-SA" in data["attribution"]
    first = data["frames"][0]
    assert first["reference"]
    # Recorded objects should remain comparatively stable in world coordinates
    # when the observer moves.
    def world(frame, oid):
        obj = next(o for o in frame["reference"] if o["id"] == oid)
        return f.to_world(frame["observer"], obj["position"])
    a, b = data["frames"][0], data["frames"][1]
    assert f.distance(world(a, 0), world(b, 0)) < 2.0
    assert f.distance(a["observer"]["position"], data["frames"][-1]["observer"]["position"]) > 5


def test_measurements_do_not_contain_reference_ids():
    data = short_recording()
    original = f.measurements(data)
    changed = copy.deepcopy(data)
    for frame in changed["frames"]:
        for obj in frame["reference"]:
            obj["id"] += 100
    assert f.measurements(changed) == original
    for frame in original:
        assert all(set(c) == {"u", "v", "depth"} for c in frame["camera"])


def test_replay_tracks_synthetic_objects():
    result = f.analyze(short_recording(20))
    assert set(result["modes"]) == set(f.MODES)
    metrics = result["modes"]["fused"]["metrics"]
    assert metrics["recall"] > 0.7
    assert metrics["rmse_m"] < 1.5
    assert all(not t["sensors"] or "range" not in t["sensors"]
               for frame in result["modes"]["camera"]["frames"] for t in frame["tracks"])


def test_camera_interruption_and_gnss_interruption():
    data = short_recording(20)
    observed = f.measurements(data, "camera_outage")
    assert not observed[8]["camera"]
    assert observed[8]["range"]
    observers = f.estimate_observer(data, "sensor_faults")
    assert not observers[8]["gnss"]
    assert observers[0]["gnss"]


def test_external_measurements_without_reference():
    data = short_recording(5)
    observed = f.measurements(data)
    for frame, obs in zip(data["frames"], observed):
        del frame["reference"]
        frame.update(obs)
    result = f.analyze(data)
    assert result["modes"]["fused"]["metrics"] is None
    assert result["modes"]["fused"]["frames"][-1]["tracks"]


@pytest.mark.parametrize("change", ["rotation", "nan", "empty", "mixed"])
def test_invalid_recordings(change):
    data = short_recording(2)
    if change == "rotation":
        data["frames"][0]["observer"]["rotation"] = [[1, 0, 0], [0, 1, 0], [0, 0, -1]]
    elif change == "nan":
        data["frames"][0]["observer"]["position"][0] = math.nan
    elif change == "empty":
        data["frames"] = []
    else:
        data["frames"][0].update(camera=[], range=[])
    with pytest.raises(ValueError):
        f.validate(data)


def test_html_escapes_imported_text():
    result = f.analyze(short_recording(2))
    result["title"] = "</script><script>alert(1)</script>"
    html = f.render_html([result])
    assert "</script><script>alert(1)</script>" not in html
    payload = re.search(r'<script id="data" type="application/json">(.*?)</script>', html, re.S).group(1)
    assert json.loads(payload)["replays"][0]["title"] == result["title"]


def test_static_site_uses_relative_links(tmp_path, monkeypatch):
    from edge_uav_tracker import studio
    from edge_uav_tracker._fusion import explorer

    monkeypatch.setattr(studio, "analyze", lambda options: {})
    monkeypatch.setattr(studio, "render_html", lambda replays: "<html>tracking</html>")
    monkeypatch.setattr(explorer, "analyze", lambda options: {})
    monkeypatch.setattr(explorer, "render_html", lambda replays: "<html>navigation</html>")
    f.build_site(tmp_path, [f.analyze(short_recording(2))])
    landing = (tmp_path / "index.html").read_text()
    links = re.findall(r'href="([^"]+)"', landing)
    assert len(links) == 3
    for link in links:
        assert link.startswith("./")
        assert (tmp_path / link).is_file()
    assert "CC BY-NC-SA" in (tmp_path / "KITTI-NOTICE.txt").read_text()


def test_convert_cli(tmp_path):
    out = tmp_path / "recording.json"
    assert f.main(["convert", "--out", str(out), "--max-frames", "3"]) == 0
    assert len(json.loads(out.read_text())["frames"]) == 3
