"""Synthetic period screen and packaged input checks."""

import pytest

from delphi2 import periods
from delphi2.periods.screen import cell_ranks, kept_trials
from delphi2.periods.views import capped_ztf

import numpy as np


def test_period_inputs(tmp_path, monkeypatch):
    rows = [dict(row_id=i, survey=("ZTF_g", "ZTF_r")[i % 2], source_jd=2450000. + i / 24)
            for i in range(700)]
    ids = sorted(row["row_id"] for row in capped_ztf(rows, "synthetic"))
    assert len(ids) == 289
    assert ids[:5] == [1, 4, 8, 9, 10]

    # One fine trial per coarse cell, with the lowest BIC at the highest frequency.
    grid = np.linspace(.12, 12., 100)
    screen = dict(grid=grid, ranks=cell_ranks(-grid), span=[0., 10 / 3])
    for regime, count in (("rich", 1), ("thin", 8)):
        np.testing.assert_array_equal(kept_trials(screen, regime), np.arange(count))

    assert all(t.device.type == "cpu" for t in periods.load_weights().values())
    weights = periods._WEIGHTS
    (tmp_path / "SHA256SUMS").write_bytes((weights / "SHA256SUMS").read_bytes())
    monkeypatch.setattr(periods, "_WEIGHTS", tmp_path)
    for name, load in (("corrected_net.pt", periods.load_weights), ("budgets.json", periods.load_budgets)):
        data = bytearray((weights / name).read_bytes())
        data[len(data) // 2] ^= 1
        (tmp_path / name).write_bytes(data)
        with pytest.raises(ValueError, match="SHA-256 mismatch"):
            load()
