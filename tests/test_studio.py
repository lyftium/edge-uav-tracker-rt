import copy
import json
import threading
from urllib.error import HTTPError
from urllib.request import Request, urlopen

import pytest

from edge_uav_tracker.studio import (
    StudioHandler,
    ThreadingHTTPServer,
    analyze,
    main,
    parse_sequence,
    render_html,
    sample_sequence,
)


def sequence():
    return {
        "width": 640,
        "height": 480,
        "fps": 10,
        "frames": [
            {"detections": [{"bbox": [100 + 3 * i, 100, 140 + 3 * i, 130], "score": 0.95}]}
            for i in range(5)
        ],
    }


def test_import_without_reference_tracks_objects_and_omits_metrics():
    result = analyze({"sequence": sequence()})
    assert result["source"] == "imported"
    assert not result["has_appearance"]
    for mode in result["modes"].values():
        assert mode["metrics"] is None
        assert len(mode["frames"][-1]) == 1
    assert result["modes"]["appearance"] == result["modes"]["motion"]


def test_annotated_import_matches_simulation():
    imported = analyze({"sequence": sample_sequence()})
    simulated = analyze({"scenario": "crossing_reid_stress"})
    assert imported["modes"] == simulated["modes"]
    assert imported["frames"] == simulated["frames"]


@pytest.mark.parametrize("change", [
    {"bbox": [10, 10, 5, 20]},
    {"bbox": [0, 0, 700, 20]},
    {"score": float("nan")},
    {"score": True},
    {"embedding": [0] * 16},
    {"embedding": [1, 2]},
])
def test_invalid_detections_are_rejected(change):
    data = sequence()
    data["frames"][0]["detections"][0].update(change)
    with pytest.raises(ValueError):
        parse_sequence(data)


def test_partial_annotations_are_rejected():
    data = copy.deepcopy(sequence())
    data["frames"][0]["ground_truth"] = []
    with pytest.raises(ValueError, match="every frame"):
        parse_sequence(data)


def test_offline_export_and_html_escaping(tmp_path):
    out = tmp_path / "demo.html"
    assert main(["export", "--out", str(out)]) == 0
    html = out.read_text(encoding="utf-8")
    assert "__STUDIO_DATA__" not in html
    assert '"live":false' in html
    replay = analyze({"sequence": sequence()})
    replay["title"] = "</script><script>alert(1)</script>"
    assert replay["title"] not in render_html([replay])


def test_local_http_import():
    server = ThreadingHTTPServer(("127.0.0.1", 0), StudioHandler)
    server.processing_lock = threading.Lock()
    thread = threading.Thread(target=server.serve_forever, daemon=True)
    thread.start()
    url = f"http://127.0.0.1:{server.server_address[1]}/api/track"

    def post(data, extra=None):
        return urlopen(Request(
            url,
            data=json.dumps(data).encode(),
            headers={"Content-Type": "application/json", **(extra or {})},
        ), timeout=10)

    try:
        with post({"sequence": sequence()}) as response:
            assert json.load(response)["source"] == "imported"
        with pytest.raises(HTTPError) as invalid:
            post({"scenario": "unknown"})
        assert invalid.value.code == 400
        with pytest.raises(HTTPError) as cross:
            post({}, {"Origin": "https://example.com"})
        assert cross.value.code == 403
    finally:
        server.shutdown()
        server.server_close()
        thread.join(timeout=5)
