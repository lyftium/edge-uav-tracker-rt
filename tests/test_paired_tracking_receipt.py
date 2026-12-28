"""No TrackEval dependency for consumers of the recorded scores."""

import json
from pathlib import Path
from statistics import mean

import pytest


def test_independent_rollup_and_frozen_scenes():
    report = json.loads((Path(__file__).parents[1] / "results/paired_tracking.json").read_text())
    rows = report["sequences"]
    assert len({(r["scenario"], r["seed"]) for r in rows}) == len(rows) == 44
    for label, repeats in (("original", {0}), ("additional", set(range(1, 11)))):
        subset = [r for r in rows if r["repeat"] in repeats]
        expected = report[label]
        assert expected["frames"] == sum(r["frames"] for r in subset) == len(repeats) * 480
        assert expected["sequences"] == len(subset) == 4 * len(repeats)
        delta = [r["motion"]["switches"] - r["appearance"]["switches"] for r in subset]
        assert sum(d > 0 for d in delta) == expected["improved"]
        assert sum(d < 0 for d in delta) == expected["worse"]
        assert delta.count(0) == expected["tied"]
        for mode in ("motion", "appearance"):
            for metric in ("switches", "local_switches"):
                assert expected[mode][metric] == sum(r[mode][metric] for r in subset)
            for metric in ("idf1", "HOTA", "AssA", "DetA"):
                assert expected[mode][metric] == pytest.approx(
                    mean(r[mode][metric] for r in subset)
                )
