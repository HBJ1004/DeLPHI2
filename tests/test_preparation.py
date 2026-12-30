"""Synthetic photometry only."""

import pytest

from delphi2 import calibrate, fink_rows
from delphi2.geometry import C_AU_PER_DAY


def series(name, days):
    return [{"row_id": f"{name}:{i}", "survey": name, "source_jd": 2459000.5 + day,
             "source_time_scale": "tdb", "magnitude": 14 + i / 100,
             "sun_vector": (2, 0, 0), "observer_vector": (0, 1, 0)}
            for i, day in enumerate(days)]


def test_minimum_and_seasons():
    # A 29-day gap stays in season one. Two 30-day gaps split off a pair and a singleton.
    rows = series("ZTF_g", [*range(16), 44, 74, 75, 105]) + series("ZTF_r", range(19))
    result = calibrate(rows, object_id="example")
    epochs = result["grouped"]["epochs"]
    assert [e["epoch_id"] for e in epochs] == ["ZTF_g:group-0000", "ZTF_g:group-0001"]
    assert [len(e["observations"]) for e in epochs] == [17, 2]
    assert epochs[0]["observations"][0]["time_jd"] == 2459000.5 - 1 / C_AU_PER_DAY
    assert list(result["audit"]["shifts"]) == ["ZTF_g"]
    decisions = result["decisions"]
    assert [r["kept"] for r in decisions] == [True] * 19 + [False] * 20
    assert [r["season"] for r in decisions] == (
        ["ZTF_g:group-0000"] * 17 + ["ZTF_g:group-0001"] * 2 + [None] * 20
    )


def test_unsupported_scale():
    rows = series("ZTF_r", range(20))
    rows[0]["source_time_scale"] = "unknown"
    with pytest.raises(ValueError, match="Unsupported time scale"):
        calibrate(rows, object_id="example")


def test_fink_alerts():
    alert = {"i:candid": 10**18 + 1, "i:fid": 1, "i:jd": 2459000.25,
             "i:magpsf": 17.5, "i:sigmapsf": .3}
    invalid = [{**alert, "i:sigmapsf": s} for s in (None, 0, -1, float("inf"), float("nan"))]
    assert fink_rows([alert, dict(alert), *invalid]) == [
        {"row_id": 10**18 + 1, "survey": "ZTF_g", "source_jd": 2459000.25 + 15 / 86400,
         "source_time_scale": "utc", "magnitude": 17.5}
    ]
    with pytest.raises(ValueError, match="Conflicting Fink photometry"):
        fink_rows([alert, {**alert, "i:magpsf": 17.6}])
