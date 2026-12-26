import pytest

from edge_uav_tracker.mot import convert_mot
from edge_uav_tracker.studio import analyze, main

INFO = """[Sequence]
name=example
frameRate=10
seqLength=4
imWidth=640
imHeight=480
"""

DET = """1,-1,100,100,40,30,0.9,-1,-1,-1
2,-1,103,100,40,30,0.9,-1,-1,-1
4,-1,-5,100,40,30,0.8,-1,-1,-1
"""

GT = """1,7,100,100,40,30,1,1,1
2,7,103,100,40,30,1,1,1
3,7,106,100,40,30,0,1,0
4,7,0,100,35,30,1,1,1
"""


def test_mot_preserves_empty_frames_and_clips_boxes():
    seq, report = convert_mot({"seqinfo": INFO, "detections": DET, "ground_truth": GT})
    assert len(seq["frames"]) == 4
    assert seq["frames"][2] == {"detections": [], "ground_truth": []}
    assert seq["frames"][3]["detections"][0]["bbox"] == [0, 100, 35, 130]
    assert report["clipped_boxes"] == 1
    assert report["ignored_annotations"] == 1


def test_mot_window_and_missing_annotations():
    result = analyze({"mot": {
        "seqinfo": INFO, "detections": DET, "start_frame": 2, "max_frames": 2
    }})
    assert result["title"] == "example"
    assert result["import_report"]["start_frame"] == 2
    assert result["import_report"]["end_frame"] == 3
    assert len(result["frames"]) == 2
    assert result["modes"]["appearance"]["metrics"] is None


def test_unscored_detections_require_explicit_confidence():
    data = {"seqinfo": INFO, "detections": "1,-1,10,10,20,20,-1,-1,-1,-1"}
    with pytest.raises(ValueError, match="no confidence"):
        convert_mot(data)
    seq, report = convert_mot({**data, "unscored_confidence": 0.9})
    assert seq["frames"][0]["detections"][0]["score"] == 0.9
    assert report["unscored_detections"] == 1


@pytest.mark.parametrize("row", [
    "1,2,3",
    "0,-1,10,10,20,20,0.9",
    "1,-1,nan,10,20,20,0.9",
    "1,-1,10,10,0,20,0.9",
    "1,-1,10,10,20,20,2",
])
def test_invalid_mot_rows_are_rejected(row):
    with pytest.raises(ValueError):
        convert_mot({"seqinfo": INFO, "detections": row})


def test_dense_detections_keep_highest_scores():
    rows = "\n".join(f"1,-1,10,10,20,20,{i / 100}" for i in range(90))
    seq, report = convert_mot({"seqinfo": INFO, "detections": rows})
    assert len(seq["frames"][0]["detections"]) == 80
    assert seq["frames"][0]["detections"][0]["score"] == 0.89
    assert report["discarded_low_score_detections"] == 10


def test_mot_directory_export(tmp_path):
    (tmp_path / "det").mkdir()
    (tmp_path / "gt").mkdir()
    (tmp_path / "seqinfo.ini").write_text(INFO)
    (tmp_path / "det" / "det.txt").write_text(DET)
    (tmp_path / "gt" / "gt.txt").write_text(GT)
    out = tmp_path / "demo.html"
    assert main(["export", "--mot", str(tmp_path), "--out", str(out)]) == 0
    assert '"import_report"' in out.read_text()
